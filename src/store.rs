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

use anyhow::{bail, Context, Result};
use rusqlite::Connection;
use std::io::Write;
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
                  hash TEXT NOT NULL);"
        )?;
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

    /// Incremental skip check. Correct for multi-chunk files (REVIEW.md B3):
    /// one file = one row check, never query_row over many.
    /// Incremental skip check (R1): compare (path,size,mtime,hash) against the
    /// `files` table. No row (or any mismatch) => changed.
    pub fn file_unchanged(&self, path: &str, size: i64, mtime: i64, hash: &str) -> Result<bool> {
        let n: i64 = self.db.query_row(
            "SELECT count(*) FROM files WHERE path=?1 AND size=?2 AND mtime=?3 AND hash=?4",
            rusqlite::params![path, size, mtime, hash],
            |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    /// Atomic per-file replace: delete + insert in ONE transaction (N8).
    pub fn replace_file(
        &mut self,
        path: &str,
        size: i64,
        mtime: i64,
        file_hash: &str,
        rows: &[ChunkRow],
    ) -> Result<()> {
        let tx = self.db.transaction()?;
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
            del_c.execute(rusqlite::params![path])?;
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
                    r.path, r.start_line, r.end_line, mtime, size, r.hash
                ])?;
                let id = tx.last_insert_rowid();
                ins_f.execute(rusqlite::params![id, r.body])?;
            }
        }
        // R1: upsert the file-level hash so skip decisions catch same-size edits.
        tx.execute(
            "INSERT INTO files(path,size,mtime,hash) VALUES (?1,?2,?3,?4)
             ON CONFLICT(path) DO UPDATE SET size=excluded.size, mtime=excluded.mtime, hash=excluded.hash",
            rusqlite::params![path, size, mtime, file_hash],
        )?;
        tx.commit()?;
        Ok(())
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
            if !Path::new(&p).exists() {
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
        Ok(self.db.query_row("SELECT count(*) FROM chunks", [], |r| r.get::<_, i64>(0))? as u64)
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
        rows.into_iter().collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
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
        rows.into_iter().collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
    }

    /// Chunk ids whose path is exactly `scope` (a file) or under
    /// `scope/` (a directory). S2: separator-aware, escaped, never
    /// `LIKE 'x%'` matching `xyz/...`.
    pub fn ids_under_scope(&self, scope: &str) -> Result<Vec<i64>> {
        let mut stmt = self.db.prepare(
            "SELECT id FROM chunks WHERE path = ?1 OR path LIKE ?2 ESCAPE '~'",
        )?;
        let rows: Vec<rusqlite::Result<i64>> = stmt
            .query_map(
                rusqlite::params![scope, format!("{}{}", escape_like(scope), "/%")],
                |r| r.get(0),
            )?
            .collect();
        rows.into_iter().collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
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
        rows.into_iter().collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
    }

    /// Resolve ids to (id, path, start_line). Errors propagate (M2).
    pub fn resolve(&self, ids: &[i64]) -> Result<Vec<(i64, String, u32)>> {
        let mut out = Vec::with_capacity(ids.len());
        let mut stmt = self.db.prepare_cached(
            "SELECT id, path, start_line FROM chunks WHERE id=?1",
        )?;
        for &id in ids {
            let r = stmt
                .query_row(rusqlite::params![id], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?, row.get::<_, u32>(2)?))
                })
                .with_context(|| format!("chunk {id} vanished from DB — index inconsistent; rerun `egr index`"))?;
            out.push(r);
        }
        Ok(out)
    }

    pub fn chunk_body(&self, id: i64) -> Result<String> {
        Ok(self.db.query_row(
            "SELECT body FROM chunks_fts WHERE rowid=?1",
            rusqlite::params![id],
            |r| r.get(0),
        )
        .with_context(|| format!("chunk {id} body missing — index inconsistent; rerun `egr index`"))?)
    }
}

/// Escape LIKE wildcards for use with `ESCAPE '~'` (R4/S2): `_` and `%`
/// are literal, `~` itself escaped.
/// Turn a raw user query into a well-formed FTS5 MATCH expression (§9.7).
/// Splits on anything that is not alphanumeric, quotes every token (so
/// keywords like AND/OR/NOT/NEAR cannot leak through as syntax), and
/// joins with an implicit AND. `html.parser`, `on-call` and
/// `registry.example.com` all become safe token lists instead of syntax
/// errors. Returns an empty string when the query has no word characters
/// (callers skip the lexical leg).
pub fn fts_query(raw: &str) -> String {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in raw.chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out.iter()
        .map(|t| format!("\"{t}\""))
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn escape_like(s: &str) -> String {
    s.replace('~', "~~").replace('%', "~%").replace('_', "~_")
}

pub struct ChunkRow {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub hash: String,
    pub body: String,
}

// ---------------------------------------------------------------------------
// vectors.bin (EGR2) — one atomic artifact: header+rowids+rows
// ---------------------------------------------------------------------------

pub fn scales_bytes(dim: u32) -> usize {
    (dim as usize) * 4
}
fn rowids_bytes(count: u32) -> usize {
    (count as usize) * 8
}
pub fn data_offset(dim: u32, count: u32) -> usize {
    HEADER_FIXED + scales_bytes(dim) + rowids_bytes(count)
}
/// Offset of row `index` within the mmap (public: search uses it).
pub fn row_offset(dim: u32, count: u32, index: u32) -> usize {
    data_offset(dim, count) + (index as usize) * (dim as usize)
}

/// Full, atomic write: vectors + rowid map in one file.
/// `rowids[i]` is the DB chunk id for vector row i. Caller guarantees
/// rows.len() == rowids.len().
pub fn write_vectors(
    path: &Path,
    dim: u32,
    rows: &[Vec<f32>],
    rowids: &[i64],
    _model_id: &str,
) -> Result<()> {
    anyhow::ensure!(rows.len() == rowids.len(), "rows/rowids length mismatch");
    let n = rows.len() as u32;
    let mut scales = vec![0f32; dim as usize];
    for r in rows {
        for (i, v) in r.iter().enumerate().take(dim as usize) {
            scales[i] = scales[i].max(v.abs());
        }
    }
    for s in scales.iter_mut() {
        if *s == 0.0 {
            *s = 1.0;
        }
    }
    let mut buf: Vec<u8> = Vec::with_capacity(
        HEADER_FIXED + scales_bytes(dim) + rowids_bytes(n) + (n as usize) * (dim as usize),
    );
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&dim.to_le_bytes());
    buf.extend_from_slice(&n.to_le_bytes());
    buf.extend_from_slice(&[0u8; HEADER_FIXED - 12]);
    for s in &scales {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    for id in rowids {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    for r in rows {
        for i in 0..dim as usize {
            let v = (r[i] / scales[i]).clamp(-1.0, 1.0);
            // symmetric int8, two's complement (decode: byte as i8 / 127 * scale)
            let q = (v * 127.0).round() as i8;
            buf.push(q as u8);
        }
    }
    let tmp = path.with_extension("tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&buf)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Header-only read. Note: cannot detect truncation beyond header; use
/// `validate()` for the full check before any scanning (N1).
pub fn read_meta(path: &Path) -> Result<StoreMeta> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hdr = [0u8; HEADER_FIXED];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != MAGIC {
        bail!("not an egr vector file (bad magic)");
    }
    Ok(StoreMeta {
        dim: u32::from_le_bytes(hdr[4..8].try_into()?),
        count: u32::from_le_bytes(hdr[8..12].try_into()?),
    })
}

/// Full structural validation (N1): magic, dim sanity, and exact file size
/// for (header + scales + rowids + rows). Any mismatch = error with a
/// rebuild instruction, never a panic in scan.
pub fn validate(path: &Path) -> Result<StoreMeta> {
    let meta = read_meta(path)?;
    if meta.dim == 0 || meta.dim > 4096 {
        bail!("vector file dim {} out of sane range — file corrupt; rerun `egr index`", meta.dim);
    }
    let size = std::fs::metadata(path)?.len() as usize;
    let expect = data_offset(meta.dim, meta.count) + (meta.count as usize) * (meta.dim as usize);
    if size != expect {
        bail!(
            "vector file truncated/corrupt: {size} bytes, header claims {expect} — \
             killed write or full disk; rerun `egr index` to rebuild"
        );
    }
    Ok(meta)
}

// ---------------------------------------------------------------------------
// Streaming rebuild (S4) + row-copy drop rebuild (S7)
// ---------------------------------------------------------------------------

/// Batch-size constant for embedding during rebuild (S4): embed_batch must
/// never receive more than this many texts in one call.
pub struct VecBatch;
impl VecBatch {
    pub const MAX: usize = 64;
}

/// Per-chunk input text for indexing, delegated to the embedder (m2).
/// The stub uses the raw body; gemma applies its document ceremony
/// (`title: <file> | text: <body>`). Both passes of the streaming rebuild
/// call this so a rebuild is byte-identical.
pub fn chunk_input<E: crate::embedder::Embedder>(
    e: &E,
    path: &str,
    body: &str,
) -> String {
    e.chunk_input(path, body)
}

/// Streamed rebuild of vectors.bin from current DB state (S4).
/// Two passes: first pass embeds pages and accumulates per-dim max-abs
/// scales (discarding vectors); second pass re-embeds pages, quantizes and
/// appends int8 rows. RSS stays O(batch * dim); embed_batch never gets
/// more than `batch` texts. Atomic tmp+rename.
///
/// The embedder receives the ceremony-decorated text it needs — the
/// `E: Embedder` implementation decides whether that means raw bodies
/// (stub) or `title: <name> | text: <body>` (gemma). Batching requires
/// **identical inputs across both passes**, so the ceremony is applied
/// here via `E::embed_page_equivalent` — no, see below: it is applied by
/// passing (path, body) through a generic `decorate` call on the
/// embedder trait's per-implementation constructor. Cleanest contract:
/// rebuild_vectors_streaming always asks the embedder for its per-chunk
/// input text via E::chunk_input(path, body).
/// Convenience wrapper kept for the tests and for any caller that does not
/// want progress reporting. Production (`cmd_index`) uses
/// [`rebuild_vectors_streaming_with_progress`].
#[cfg_attr(not(test), allow(dead_code))]
pub fn rebuild_vectors_streaming<E: crate::embedder::Embedder>(
    st: &Store,
    emb: &mut E,
    batch: usize,
) -> Result<()> {
    rebuild_vectors_streaming_with_progress(st, emb, batch, None)
}

/// Same as [`rebuild_vectors_streaming`], but reports progress.
///
/// `progress` receives `(done_chunks, total_chunks)`; `total` is the DB chunk
/// count at start, so the caller can render a percentage and an ETA. A long
/// index used to be a silent black box for minutes — this is the hook that
/// makes it visible without threading a UI dependency into the store.
pub fn rebuild_vectors_streaming_with_progress<E: crate::embedder::Embedder>(
    st: &Store,
    emb: &mut E,
    batch: usize,
    mut progress: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<()> {
    let batch = batch.clamp(1, VecBatch::MAX);
    let dim = emb.dim() as usize;
    let total = st.count()? as usize;

    // Pass 1: embed once, collect scales + rowids, spill fp32 rows to disk.
    // The spill kills the second embed (old pass 2 re-ran inference just to
    // re-quantize): peak RSS stays O(page*dim); disk holds the corpus-sized
    // fp32 copy (256 B/chunk at dim 64 — trivial next to SQLite).
    let spill = st.vec_path.with_extension("spill");
    let mut scales = vec![0f32; dim];
    let mut rowids: Vec<i64> = Vec::new();
    let mut offset = 0usize;
    {
        let mut sf = std::fs::File::create(&spill)?;
        loop {
            let page = st.chunk_page_with_path(offset, batch)?;
            if page.is_empty() {
                break;
            }
            let texts: Vec<String> = page
                .iter()
                .map(|(_, path, body)| chunk_input(emb, path, body))
                .collect();
            let vecs = emb.embed_batch(&texts)?;
            anyhow::ensure!(
                vecs.len() == page.len(),
                "embedder returned {} vectors for {} texts",
                vecs.len(),
                page.len()
            );
            let mut buf = Vec::with_capacity(page.len() * dim * 4);
            for (v, (id, _, _)) in vecs.iter().zip(page.iter()) {
                rowids.push(*id);
                for i in 0..dim {
                    if v[i].abs() > scales[i] {
                        scales[i] = v[i].abs();
                    }
                    buf.extend_from_slice(&v[i].to_le_bytes());
                }
            }
            sf.write_all(&buf)?;
            offset += page.len();
            if let Some(cb) = progress.as_mut() {
                cb(offset, total);
            }
        }
        sf.sync_all()?;
    }
    for s in scales.iter_mut() {
        if *s == 0.0 {
            *s = 1.0;
        }
    }
    let n = rowids.len() as u32;

    // Write header + scales + rowids first.
    let tmp = st.vec_path.with_extension("tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(MAGIC)?;
        f.write_all(&(dim as u32).to_le_bytes())?;
        f.write_all(&n.to_le_bytes())?;
        f.write_all(&[0u8; HEADER_FIXED - 12])?;
        for s in &scales {
            f.write_all(&s.to_le_bytes())?;
        }
        for id in &rowids {
            f.write_all(&id.to_le_bytes())?;
        }
        f.sync_all()?;
    }
    // Pass 2: quantize from the spill — NO second inference.
    {
        let mut f = std::fs::OpenOptions::new().append(true).open(&tmp)?;
        let mut sf = std::fs::File::open(&spill)?;
        let mut row = vec![0u8; dim * 4];
        for _ in 0..n {
            std::io::Read::read_exact(&mut sf, &mut row)?;
            let mut qrow = Vec::with_capacity(dim);
            for i in 0..dim {
                let b = [row[i * 4], row[i * 4 + 1], row[i * 4 + 2], row[i * 4 + 3]];
                let v = f32::from_le_bytes(b);
                let qv = (v / scales[i]).clamp(-1.0, 1.0);
                qrow.push(((qv * 127.0).round() as i8) as u8);
            }
            f.write_all(&qrow)?;
        }
        f.sync_all()?;
    }
    std::fs::rename(&tmp, &st.vec_path)?;
    let _ = std::fs::remove_file(&spill);
    Ok(())
}

/// Rewrite vectors.bin after a drop WITHOUT re-embedding (S7): copy
/// surviving rows from the CURRENT vectors.bin using its in-file rowid map.
/// No embedder call. Scales/dim preserved.
pub fn rebuild_vectors_from_db(st: &Store) -> Result<()> {
    let vi = crate::search::VectorIndex::open(&st.vec_path)?;
    let dim = vi.dim;
    let old_count = vi.count;
    let scales = vi.scales();

    // surviving chunk ids in DB
    let mut stmt = st.db.prepare("SELECT id FROM chunks")?;
    let ids: Vec<i64> = stmt
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let surviving: std::collections::HashSet<i64> = ids.into_iter().collect();

    let mut new_rowids: Vec<i64> = Vec::new();
    let mut new_rows: Vec<Vec<u8>> = Vec::new();
    for row in 0..old_count {
        let rid = vi.rowid(row)?;
        if surviving.contains(&rid) {
            new_rowids.push(rid);
            new_rows.push(vi.raw_row(row)?.to_vec());
        }
    }

    let n = new_rowids.len() as u32;
    let tmp = st.vec_path.with_extension("tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(MAGIC)?;
        f.write_all(&dim.to_le_bytes())?;
        f.write_all(&n.to_le_bytes())?;
        f.write_all(&[0u8; HEADER_FIXED - 12])?;
        for s in &scales {
            f.write_all(&s.to_le_bytes())?;
        }
        for id in &new_rowids {
            f.write_all(&id.to_le_bytes())?;
        }
        for r in &new_rows {
            f.write_all(r)?;
        }
        f.sync_all()?;
    }
    std::fs::rename(&tmp, &st.vec_path)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::{Embedder, StubEmbedder};


    struct CountingEmb {
        inner: StubEmbedder,
        max_batch: usize,
    }

    impl Embedder for CountingEmb {
        fn dim(&self) -> u32 {
            self.inner.dim()
        }
        fn model_id(&self) -> &str {
            self.inner.model_id()
        }
        fn chunk_input(&self, path: &str, body: &str) -> String {
            self.inner.chunk_input(path, body)
        }
        fn embed_batch(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            if texts.len() > self.max_batch {
                self.max_batch = texts.len();
            }
            self.inner.embed_batch(texts)
        }
    }

    #[test]
    fn streaming_rebuild_bounded_and_matches_write_vectors() {
        let dir = std::env::temp_dir().join("egr-test-stream");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut emb = CountingEmb {
            inner: StubEmbedder::new(8),
            max_batch: 0,
        };
        let mut st = Store::open(&dir, emb.model_id(), 8).unwrap();
        let rows: Vec<ChunkRow> = (0..200)
            .map(|i| ChunkRow {
                path: "f.txt".into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: format!("h{i}"),
                body: format!("body {i}"),
            })
            .collect();
        st.replace_file("f.txt", 10, 1, "hash", &rows).unwrap();

        rebuild_vectors_streaming(&st, &mut emb, VecBatch::MAX).unwrap();
        assert!(emb.max_batch <= 64, "max batch {}", emb.max_batch);

        // Compare against write_vectors using the same vectors.
        let mut all_vecs: Vec<Vec<f32>> = Vec::new();
        let mut all_ids: Vec<i64> = Vec::new();
        let mut off = 0usize;
        loop {
            let page = st.chunk_page(off, 64).unwrap();
            if page.is_empty() {
                break;
            }
            let texts: Vec<String> = page.iter().map(|(_, b)| b.clone()).collect();
            let vs = emb.inner.embed_batch(&texts).unwrap();
            all_vecs.extend(vs);
            for (id, _) in &page {
                all_ids.push(*id);
            }
            off += page.len();
        }
        let other = dir.join("other.bin");
        write_vectors(&other, 8, &all_vecs, &all_ids, emb.model_id()).unwrap();
        assert_eq!(
            std::fs::read(&st.vec_path).unwrap(),
            std::fs::read(&other).unwrap()
        );

        let vi = crate::search::VectorIndex::open(&st.vec_path).unwrap();
        assert_eq!(vi.count, 200);
    }

    #[test]
    fn row_copy_drop_rebuild() {
        let dir = std::env::temp_dir().join("egr-test-dropcopy");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut emb = CountingEmb {
            inner: StubEmbedder::new(8),
            max_batch: 0,
        };
        let mut st = Store::open(&dir, emb.model_id(), 8).unwrap();
        // two files
        let a_rows: Vec<ChunkRow> = (0..25)
            .map(|i| ChunkRow {
                path: "a.txt".into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: format!("h{i}"),
                body: format!("body {i}"),
            })
            .collect();
        let b_rows: Vec<ChunkRow> = (25..50)
            .map(|i| ChunkRow {
                path: "b.txt".into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: format!("h{i}"),
                body: format!("body {i}"),
            })
            .collect();
        st.replace_file("a.txt", 10, 1, "ha", &a_rows).unwrap();
        st.replace_file("b.txt", 10, 1, "hb", &b_rows).unwrap();
        rebuild_vectors_streaming(&st, &mut emb, VecBatch::MAX).unwrap();
        // drop a.txt
        st.delete_path("a.txt").unwrap();
        rebuild_vectors_from_db(&st).unwrap();
        let vi = crate::search::VectorIndex::open(&st.vec_path).unwrap();
        assert_eq!(vi.count as usize, st.count().unwrap() as usize);
        assert_eq!(vi.count, 25);
    }

    #[test]
    fn file_unchanged_detects_hash_change() {
        let dir = std::env::temp_dir().join("egr-test-filehash");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st = Store::open(&dir, "stub-8", 8).unwrap();
        st.db
            .execute(
                "INSERT INTO files(path,size,mtime,hash) VALUES ('p',10,1,'h')",
                [],
            )
            .unwrap();
        assert!(st.file_unchanged("p", 10, 1, "h").unwrap());
        assert!(!st.file_unchanged("p", 10, 1, "h2").unwrap());
        assert!(!st.file_unchanged("p", 11, 1, "h").unwrap());
        assert!(!st.file_unchanged("p", 10, 2, "h").unwrap());
        assert!(!st.file_unchanged("q", 10, 1, "h").unwrap());
    }

    #[test]
    fn fts_query_sanitizes_punctuation() {
        // §9.7: punctuation must never reach FTS5 as syntax.
        assert_eq!(fts_query("html.parser"), "\"html\" \"parser\"");
        assert_eq!(fts_query("on-call"), "\"on\" \"call\"");
        assert_eq!(
            fts_query("registry.example.com"),
            "\"registry\" \"example\" \"com\""
        );
        // FTS5 keywords are neutralised by quoting
        assert_eq!(fts_query("AND OR NOT"), "\"AND\" \"OR\" \"NOT\"");
        assert_eq!(fts_query("NEAR(a b)"), "\"NEAR\" \"a\" \"b\"");
        assert_eq!(fts_query("access_token"), "\"access_token\"");
        // no word characters → no lexical leg
        assert_eq!(fts_query("..."), "");
        assert_eq!(fts_query("   "), "");
    }
}