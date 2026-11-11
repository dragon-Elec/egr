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
                 hash TEXT NOT NULL);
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
                 vec BLOB NOT NULL);"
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

    /// Resolve ids to (id, path, start_line, end_line). Errors propagate (M2).
    /// `end_line` rides along so search results can tell an agent where the
    /// chunk ENDS (a chunk is up to 2000 chars / ~120 lines — `start_line`
    /// alone put readers ~119 lines away from the text that matched).
    pub fn resolve(&self, ids: &[i64]) -> Result<Vec<(i64, String, u32, u32)>> {
        let mut out = Vec::with_capacity(ids.len());
        let mut stmt = self.db.prepare_cached(
            "SELECT id, path, start_line, end_line FROM chunks WHERE id=?1",
        )?;
        for &id in ids {
            let r = stmt
                .query_row(rusqlite::params![id], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, u32>(2)?,
                        row.get::<_, u32>(3)?,
                    ))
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
/// Split a raw query into its word tokens (alphanumeric + `_`), case
/// preserved. Same tokenizer boundary `fts_query` uses — the snippet leg and
/// the FTS leg must agree on what a "term" is. Snippet matching lowercases
/// internally (find_ci), so no case change here: fts_query's quoted output
/// must stay byte-identical to the pre-refactor form.
pub fn fts_tokens(raw: &str) -> Vec<String> {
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
    out
}

/// Turn a raw user query into a well-formed FTS5 MATCH expression (§9.7).
/// Splits on anything that is not alphanumeric, quotes every token (so
/// keywords like AND/OR/NOT/NEAR cannot leak through as syntax), and
/// joins with an implicit AND. `html.parser`, `on-call` and
/// `registry.example.com` all become safe token lists instead of syntax
/// errors. Returns an empty string when the query has no word characters
/// (callers skip the lexical leg).
pub fn fts_query(raw: &str) -> String {
    fts_tokens(raw)
        .iter()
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
/// One embedding pass pages over chunks in rowid order (≤ `batch` per call),
/// accumulates per-dim max-abs scales and spills fp32 rows to disk;
/// [`finish_vectors_file`] then quantizes from the spill with no second
/// inference. RSS stays O(page * dim); embed_batch never gets more than
/// `batch` texts. Atomic tmp+rename.
///
/// The embedder receives the ceremony-decorated text it needs — the
/// `E: Embedder` implementation decides whether that means raw bodies
/// (stub) or `title: <name> | text: <body>` (gemma), via
/// `E::chunk_input(path, body)`.
///
/// Cache-blind (embeds every chunk every run) — the SPEC §9.1 gap.
/// Production (`cmd_index`) uses [`rebuild_vectors_cached`], which embeds
/// only chunks whose content hash is absent from `chunk_vectors`. Kept for
/// the tests (it is the uncached arm of the byte-identity regression test)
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
    finish_vectors_file(st, dim, &mut scales, rowids, &spill)
}

/// Shared tail of every streaming rebuild path (uncached and cached, SPEC
/// §3/§9.1): write the EGR2 file — header + per-dim scales + rowid map,
/// then int8 rows quantized from the fp32 spill — as one atomic tmp+rename.
/// One function so the two paths cannot drift in byte layout;
/// `vector_file_is_byte_identical_cached_vs_uncached` holds them to it.
///
/// `scales` arrives as raw per-dim max-abs and is dead-dim-normalized here.
/// Callers must pass the max over the COMPLETE vector set being written
/// (cached + fresh): the scales are what makes int8 representable, and
/// computing them over only the new rows would change the quantization of
/// the cached ones (a silent byte-layout change, the exact bug class the
/// byte-identity test exists to catch).
fn finish_vectors_file(
    st: &Store,
    dim: usize,
    scales: &mut [f32],
    rowids: Vec<i64>,
    spill: &Path,
) -> Result<()> {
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
        for s in scales.iter() {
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
        let mut sf = std::fs::File::open(spill)?;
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
    let _ = std::fs::remove_file(spill);
    Ok(())
}

/// Cache-aware rebuild of vectors.bin (SPEC §9.1): embed ONLY chunks whose
/// cache key has no valid row in `chunk_vectors`; serve the rest from the
/// cache. The output file is byte-identical to what the uncached rebuild
/// produces for the same DB and embedder — held by
/// `vector_file_is_byte_identical_cached_vs_uncached`.
///
/// **The key is the hash of the EXACT string handed to the embedder**
/// (`Embedder::chunk_input(path, body)`, ceremony applied), not of the raw
/// body: f2llm/gemma embed `title: <file> | text: <body>`, so the same body
/// under a different filename — or under a different `--doc-title` mode —
/// is a DIFFERENT vector. A body-keyed cache would silently serve stale
/// vectors on rename. A row is a hit only when key AND model_id AND dim all
/// match the querying run; the key alone does not encode the model, so the
/// model_id/dim columns gate every probe. Key format: full blake3 hex (64
/// chars, same convention as `chunks.hash`) of the embedded text.
///
/// Memory bound (SPEC §2.2/§3, non-negotiable): same spill pattern as the
/// uncached path. Peak RSS is O(page × dim): fp32 rows go to vectors.spill
/// page by page (never a Vec<Vec<f32>> of the corpus) and the EGR2 writer
/// streams row-by-row from the spill. The DB holds the only corpus-sized
/// persistent copy (the cache itself).
///
/// One transaction covers the page loop: cache inserts made on earlier
/// pages are visible to later pages' probes on the same connection, so a
/// corpus with duplicate embedded texts embeds each distinct text once.
/// `INSERT OR REPLACE` (not plain INSERT) because the key slot must be
/// reclaimable — a dim- or model-mismatched row occupying the key is
/// overwritten by the fresh, valid one.
///
/// `progress` receives the same `(done, total)` contract as the uncached
/// path, over the complete chunk set (cached rows count as done too).
pub fn rebuild_vectors_cached<E: crate::embedder::Embedder>(
    st: &Store,
    emb: &mut E,
    batch: usize,
    mut progress: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<CacheStats> {
    let batch = batch.clamp(1, VecBatch::MAX);
    let dim = emb.dim() as usize;
    // model_id is a probe gate, not just metadata: it hashes weights AND
    // tokenizer (SPEC §5.5), so a model change never serves old vectors.
    let model_id = emb.model_id().to_string();
    let total = st.count()? as usize;
    let mut stats = CacheStats::default();

    let spill = st.vec_path.with_extension("spill");
    let mut scales = vec![0f32; dim];
    let mut rowids: Vec<i64> = Vec::new();
    let mut offset = 0usize;

    let tx = st.db.unchecked_transaction()?;
    // Keys touched by THIS run — the pruning set. A cache row whose key never
    // appears here is stale (content deleted/edited, or ceremony/model
    // changed under it) and is deleted after the vector write, so the table
    // cannot grow forever. Temp table: connection-scoped, survives the
    // commit below for the prune step.
    tx.execute_batch(
        "CREATE TEMP TABLE IF NOT EXISTS cache_keys_run(key TEXT PRIMARY KEY);
         DELETE FROM cache_keys_run;",
    )?;
    {
        let mut probe = tx.prepare_cached(
            "SELECT vec FROM chunk_vectors WHERE key=?1 AND model_id=?2 AND dim=?3",
        )?;
        let mut ins = tx.prepare_cached(
            "INSERT OR REPLACE INTO chunk_vectors(key,model_id,dim,vec) VALUES (?1,?2,?3,?4)",
        )?;
        let mut mark = tx
            .prepare_cached("INSERT OR IGNORE INTO cache_keys_run(key) VALUES (?1)")?;
        let mut sf = std::fs::File::create(&spill)?;
        loop {
            let page = st.chunk_page_with_path(offset, batch)?;
            if page.is_empty() {
                break;
            }
            // Page slot plan: every row's fp32 bytes go into a per-page slot
            // (cached ones straight from the blob), misses are embedded as
            // one sub-batch (≤ page.len() ≤ batch ≤ VecBatch::MAX — held by
            // `cache_respects_batch_bound`) and fill the remaining slots.
            // The spill is then written in PAGE order: EGR2 row i must be
            // DB order i, and hits/misses interleave arbitrarily.
            let mut slots: Vec<Option<Vec<u8>>> = Vec::with_capacity(page.len());
            let mut texts: Vec<String> = Vec::new();
            let mut miss: Vec<(usize, String)> = Vec::new(); // (page index, key)
            for (idx, (id, path, body)) in page.iter().enumerate() {
                // Cache key = blake3 of the embedded text (see doc comment):
                // everything that decides the vector — body, path ceremony,
                // doc-title mode — is baked into this one string.
                let embedded = chunk_input(emb, path, body);
                let key = blake3::hash(embedded.as_bytes()).to_hex().to_string();
                let cached: Option<Vec<u8>> = probe
                    .query_row(
                        rusqlite::params![key, model_id, dim as i64],
                        |r| r.get::<_, Vec<u8>>(0),
                    )
                    .map(Some)
                    .or_else(|e| match e {
                        rusqlite::Error::QueryReturnedNoRows => Ok(None),
                        _ => Err(e),
                    })?;
                mark.execute(rusqlite::params![key])?;
                rowids.push(*id);
                match cached {
                    Some(blob) => {
                        // len == dim*4 is implied by the `dim=?` predicate,
                        // but a truncated/corrupt blob must never reach the
                        // writer silently (no silent failures).
                        anyhow::ensure!(
                            blob.len() == dim * 4,
                            "chunk_vectors blob for key {key} is {} bytes, expected {} — \
                             cache corrupt; delete <root>/egr or run `egr index --force`",
                            blob.len(),
                            dim * 4
                        );
                        for i in 0..dim {
                            let b = f32::from_le_bytes(
                                blob[i * 4..i * 4 + 4].try_into().expect("sliced 4 bytes"),
                            );
                            if b.abs() > scales[i] {
                                scales[i] = b.abs();
                            }
                        }
                        stats.hits += 1;
                        slots.push(Some(blob));
                    }
                    None => {
                        stats.misses += 1;
                        miss.push((idx, key));
                        slots.push(None);
                        texts.push(embedded);
                    }
                }
            }
            if !texts.is_empty() {
                let vecs = emb.embed_batch(&texts)?;
                anyhow::ensure!(
                    vecs.len() == texts.len(),
                    "embedder returned {} vectors for {} texts",
                    vecs.len(),
                    texts.len()
                );
                stats.embedded += vecs.len();
                for (v, (idx, key)) in vecs.iter().zip(miss.iter()) {
                    anyhow::ensure!(
                        v.len() == dim,
                        "embedder returned a {}-dim vector, expected {dim}",
                        v.len()
                    );
                    let mut blob = Vec::with_capacity(dim * 4);
                    for i in 0..dim {
                        if v[i].abs() > scales[i] {
                            scales[i] = v[i].abs();
                        }
                        blob.extend_from_slice(&v[i].to_le_bytes());
                    }
                    ins.execute(rusqlite::params![key, model_id, dim as i64, blob])?;
                    slots[*idx] = Some(
                        v.iter()
                            .flat_map(|f| f.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    );
                }
            }
            // Spill the page in row order; an empty slot here is a logic
            // bug, not a runtime condition — fail loudly rather than write
            // a misaligned corpus.
            anyhow::ensure!(
                slots.iter().all(|s| s.is_some()),
                "internal error: page row left without a vector"
            );
            for s in slots.iter() {
                sf.write_all(s.as_ref().expect("slot checked above"))?;
            }
            offset += page.len();
            if let Some(cb) = progress.as_mut() {
                cb(offset, total);
            }
        }
        sf.sync_all()?;
    }
    tx.commit()?;

    // Scales cover the COMPLETE set (cached + fresh) by construction: hits
    // contributed theirs from the blobs above, misses from the fresh rows.
    finish_vectors_file(st, dim, &mut scales, rowids, &spill)?;

    // Prune stale rows: keys this run never touched (deleted/edited content,
    // or ceremony/model change). After the vector write, same run (§9.1).
    // `drop` paths do NOT prune — the cache is keyed on embedded text and a
    // dropped file's vectors should survive for a re-index.
    stats.pruned = prune_chunk_vectors(&st.db)?;
    Ok(stats)
}

/// Telemetry for [`rebuild_vectors_cached`]. `hits + misses == total
/// chunks`; `embedded == misses` (every miss is embedded exactly once, in
/// this run). Kept as separate fields so a future writer that embeds a
/// subset differently cannot silently redefine `embedded`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: usize,
    pub misses: usize,
    pub embedded: usize,
    pub pruned: usize,
}

/// Delete `chunk_vectors` rows whose key was not touched by the current
/// index run (`cache_keys_run` is filled by [`rebuild_vectors_cached`]).
/// Without this the table grows forever across edits, deletions and
/// ceremony/model changes. Returns rows removed. Errors propagate —
/// never silent (§2.5).
pub fn prune_chunk_vectors(db: &Connection) -> Result<usize> {
    Ok(db.execute(
        "DELETE FROM chunk_vectors WHERE key NOT IN (SELECT key FROM cache_keys_run)",
        [],
    )?)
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


    /// Test double: StubEmbedder core + counters (max embed_batch width,
    /// total texts asked to embed, embed_batch call count) + the two knobs
    /// the cache key depends on (SPEC §9.1): document ceremony (none = raw
    /// body, file = `title: <path> | text: <body>`, mirroring f2llm/gemma)
    /// and a model_id override (a different model must never be served
    /// another model's vectors). One double, not a parallel one.
    struct CountingEmb {
        inner: StubEmbedder,
        max_batch: usize,
        texts_seen: usize,
        calls: usize,
        /// When true, apply `title: <path> | text: <body>` ceremony like
        /// f2llm/gemma (SPEC §5); when false, raw body like the stub.
        /// This is the knob the §9.1 cache key tracks.
        doc_title: bool,
        /// Override model_id (default: the stub's own) — a different model
        /// must never be served another model's vectors.
        model_override: Option<String>,
    }

    impl CountingEmb {
        fn raw(dim: u32) -> Self {
            Self {
                inner: StubEmbedder::new(dim),
                max_batch: 0,
                texts_seen: 0,
                calls: 0,
                doc_title: false,
                model_override: None,
            }
        }
    }

    impl Embedder for CountingEmb {
        fn dim(&self) -> u32 {
            self.inner.dim()
        }
        fn model_id(&self) -> &str {
            self.model_override.as_deref().unwrap_or_else(|| self.inner.model_id())
        }
        fn chunk_input(&self, path: &str, body: &str) -> String {
            if self.doc_title {
                format!("title: {path} | text: {body}")
            } else {
                self.inner.chunk_input(path, body)
            }
        }
        fn embed_batch(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            if texts.len() > self.max_batch {
                self.max_batch = texts.len();
            }
            self.texts_seen += texts.len();
            self.calls += 1;
            self.inner.embed_batch(texts)
        }
    }

    #[test]
    fn streaming_rebuild_bounded_and_matches_write_vectors() {
        let dir = std::env::temp_dir().join("egr-test-stream");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut emb = CountingEmb::raw(8);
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
        let mut emb = CountingEmb::raw(8);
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

    /// resolve() must hand back the chunk's END line too: a chunk is up to
    /// 2000 chars / ~120 lines, and start_line alone put readers ~119 lines
    /// away from the text that matched.
    #[test]
    fn line_end_is_emitted() {
        let dir = std::env::temp_dir().join("egr-test-resolve-lines");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st = Store::open(&dir, "stub-8", 8).unwrap();
        let mut st = st;
        // rows_for stamps end_line = start_line (single-line convention), so
        // derive real spans here: chunk bodies of 5 and 2 lines starting at
        // 1 and 6, the same shape the chunker emits (1-based, contiguous).
        let mut rows = rows_for("multi.txt", &[
            "alpha\nbeta\ngamma\ndelta\nepsilon",
            "zeta\neta",
        ]);
        rows[0].start_line = 1;
        rows[0].end_line = 5;
        rows[1].start_line = 6;
        rows[1].end_line = 7;
        st.replace_file("multi.txt", 10, 1, "h", &rows).unwrap();
        let ids: Vec<i64> = {
            let mut q = st.db.prepare("SELECT id FROM chunks ORDER BY start_line").unwrap();
            let rows = q.query_map([], |r| r.get(0)).unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        let got = st.resolve(&ids).unwrap();
        assert_eq!(got.len(), 2);
        // Chunk 1: lines 1..=5. Chunk 2: lines 6..=7 (1-based, contiguous).
        assert_eq!(got[0], (ids[0], "multi.txt".to_string(), 1, 5), "got: {:?}", got[0]);
        assert_eq!(got[1], (ids[1], "multi.txt".to_string(), 6, 7), "got: {:?}", got[1]);
        assert!(got[0].3 > got[0].2, "end must exceed start for a multi-line chunk");
    }

    // ------------------------------------------------------------------
    // SPEC §9.1: embedding cache. Key = blake3 of the EMBEDDED text
    // (ceremony applied), gated by model_id + dim. Store-level doubles
    // only, driven through the public API.
    // ------------------------------------------------------------------

    /// Chunk rows with real body hashes, mirroring what cmd_index stores.
    fn rows_for(path: &str, bodies: &[&str]) -> Vec<ChunkRow> {
        bodies
            .iter()
            .enumerate()
            .map(|(i, b)| ChunkRow {
                path: path.into(),
                start_line: i as u32,
                end_line: i as u32,
                hash: blake3::hash(b.as_bytes()).to_hex().to_string(),
                body: (*b).to_string(),
            })
            .collect()
    }

    #[test]
    fn cache_hit_second_run_embeds_nothing() {
        // A warm re-index of identical content must embed zero chunks. The
        // second rebuild runs against a re-opened Store — the cache lives
        // in the DB, not in process memory.
        let dir = std::env::temp_dir().join("egr-test-cache-warm");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file(
            "a.txt",
            1,
            1,
            "fa",
            &rows_for("a.txt", &["alpha body", "beta body"]),
        )
        .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(s.hits, 0, "cold run must be all misses");
            assert_eq!(s.misses, 2);
            assert_eq!(emb.texts_seen, 2, "cold run embeds every chunk");
        }
        // Same content restored (new file row, identical chunk bodies).
        st.replace_file(
            "a.txt",
            1,
            2,
            "fb",
            &rows_for("a.txt", &["alpha body", "beta body"]),
        )
        .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, 0, "warm run must embed nothing, got {} misses", s.misses);
        assert_eq!(s.hits, 2, "warm run serves every chunk from cache");
        assert_eq!(emb.texts_seen, 0, "model must not see any text on a warm run");
        assert_eq!(emb.calls, 0, "embed_batch must not be invoked at all");
    }

    #[test]
    fn cache_miss_on_changed_text() {
        let dir = std::env::temp_dir().join("egr-test-cache-edit");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &rows_for("a.txt", &["one", "two", "three"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 3);
        }
        // one chunk's body changes -> only that one misses
        st.replace_file(
            "a.txt",
            1,
            2,
            "fb",
            &rows_for("a.txt", &["one", "two changed", "three"]),
        )
        .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, 1, "only the edited chunk must miss");
        assert_eq!(s.hits, 2, "unchanged chunks stay cached");
        assert_eq!(emb.texts_seen, 1, "only the edited chunk reaches the model");
    }

    #[test]
    fn cache_misses_on_path_change_with_file_ceremony() {
        // The key must track what the model is SHOWN. With `title: <file>`
        // ceremony (f2llm/gemma default, SPEC §5), the same body under a
        // different path is a DIFFERENT embedded text, hence a different
        // key: serving the cached vector would be a stale-vector bug.
        let dir = std::env::temp_dir().join("egr-test-cache-renamed");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &rows_for("a.txt", &["same body"]))
            .unwrap();
        {
            let mut emb = CountingEmb {
                doc_title: true,
                ..CountingEmb::raw(8)
            };
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 1);
        }
        // same body, different path, same file-title ceremony
        st.replace_file("b.txt", 1, 1, "fb", &rows_for("b.txt", &["same body"]))
            .unwrap();
        let mut emb = CountingEmb {
            doc_title: true,
            ..CountingEmb::raw(8)
        };
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 1,
            "path change with file-title ceremony must MISS: the embedded text \
             changed ('title: b.txt | …' vs 'title: a.txt | …') — a hit would be \
             a stale vector"
        );
        assert_eq!(s.hits, 1, "the original path's chunk stays cached");
        assert_eq!(emb.texts_seen, 1, "the renamed chunk must be re-embedded");
    }

    #[test]
    fn cache_hits_on_path_change_when_ceremony_is_none() {
        // Same scenario with raw ceremony: the model is shown the body
        // alone, so the renamed file's chunk is the SAME embedded text and
        // must HIT. Together with the file-ceremony test above this pins
        // the real rule: the key tracks the embedded text — not the body,
        // not the path.
        let dir = std::env::temp_dir().join("egr-test-cache-renamed-raw");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &rows_for("a.txt", &["same body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8); // doc_title = false
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 1);
        }
        st.replace_file("b.txt", 1, 1, "fb", &rows_for("b.txt", &["same body"]))
            .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 0,
            "same body + raw ceremony must HIT even after a rename: the model \
             sees the identical string"
        );
        assert_eq!(s.hits, 2, "both chunks served from cache");
        assert_eq!(emb.texts_seen, 0);
    }

    #[test]
    fn cache_misses_on_model_id_change() {
        // The key does not encode the model: model_id (which hashes weights
        // AND tokenizer, SPEC §5.5) gates every probe. A row stored under a
        // different model_id is a miss even though the key matches.
        let dir = std::env::temp_dir().join("egr-test-cache-model");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &rows_for("a.txt", &["some body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        }
        let mut emb = CountingEmb {
            model_override: Some("stub-8-other:abcdef0123456789:fedcba9876543210".into()),
            ..CountingEmb::raw(8)
        };
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 1,
            "a cache row stored under a different model_id must MISS — the key \
             does not encode the model"
        );
        assert_eq!(s.hits, 0);
        assert_eq!(emb.texts_seen, 1, "the chunk must be re-embedded for the new model");
    }

    #[test]
    fn cache_dim_mismatch_is_a_miss() {
        // Belt and braces: even a short-dim row under a valid key and
        // model_id must never be served.
        let dir = std::env::temp_dir().join("egr-test-cache-dimmismatch");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &rows_for("a.txt", &["dim probe body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        }
        // Corrupt the stored row's dim (key and model_id stay plausible).
        st.db.execute("UPDATE chunk_vectors SET dim = dim - 1", []).unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(
            s.misses, 1,
            "a dim-mismatched cache row must be treated as a miss, never served"
        );
        assert_eq!(s.hits, 0);
        assert_eq!(emb.texts_seen, 1);
    }

    #[test]
    fn vector_file_is_byte_identical_cached_vs_uncached() {
        // The regression that matters most (SPEC §3/§9.1): the cached path
        // must produce EXACTLY the bytes the uncached path produces for
        // the same DB and embedder. If not, the cache changed semantics —
        // row order, scales or quantization — and every downstream reader
        // (drop's row-copy, search) would see a different artifact.
        let make = |name: &str| {
            let dir = std::env::temp_dir().join(format!("egr-test-cache-bytes-{name}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let mut st = Store::open(&dir, "stub-8", 8).unwrap();
            // 37 rows — prime-ish, so batch 7 pages end mid-corpus and the
            // warm run's hit/miss interleaving is exercised too.
            let bodies: Vec<String> = (0..37u32).map(|i| format!("body text {i}")).collect();
            let refs: Vec<&str> = bodies.iter().map(String::as_str).collect();
            st.replace_file("a.txt", 1, 1, "fa", &rows_for("a.txt", &refs))
                .unwrap();
            st
        };
        let st_unc = make("unc");
        let mut emb_unc = CountingEmb::raw(8);
        rebuild_vectors_streaming(&st_unc, &mut emb_unc, 7).unwrap();

        let st_cache = make("cach");
        let mut emb_cache = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st_cache, &mut emb_cache, 7, None).unwrap();
        assert_eq!(s.hits + s.misses, 37);
        // Run cached twice: the second run is the warm path and must
        // reproduce the same bytes too.
        let s2 = rebuild_vectors_cached(&st_cache, &mut emb_cache, 7, None).unwrap();
        assert_eq!(s2.misses, 0, "second cached run must be all hits");

        let a = std::fs::read(&st_unc.vec_path).unwrap();
        let b = std::fs::read(&st_cache.vec_path).unwrap();
        assert_eq!(a, b, "cached and uncached vector files must be byte-identical");
    }

    #[test]
    fn stale_cache_rows_are_pruned() {
        let dir = std::env::temp_dir().join("egr-test-cache-prune");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        st.replace_file("a.txt", 1, 1, "fa", &rows_for("a.txt", &["old body"]))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(s.misses, 1);
            assert_eq!(s.pruned, 0);
        }
        let n: i64 = st
            .db
            .query_row("SELECT count(*) FROM chunk_vectors", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1, "cache holds one row after the cold run");
        // Replace the content entirely: the old key disappears from this
        // run's key set and its row must be pruned in the same run.
        st.replace_file("a.txt", 2, 2, "fb", &rows_for("a.txt", &["brand new body"]))
            .unwrap();
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, 1);
        assert_eq!(s.pruned, 1, "the old body's cache row must be pruned");
        let n: i64 = st
            .db
            .query_row("SELECT count(*) FROM chunk_vectors", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1, "only the current run's key survives");
    }

    #[test]
    fn cache_respects_batch_bound() {
        // SPEC §2/§3: embed_batch must never see more than VecBatch::MAX
        // texts — on the cold pass (all misses), the warm pass (no calls)
        // and a mixed hit/miss corpus.
        let dir = std::env::temp_dir().join("egr-test-cache-batch");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = Store::open(&dir, "stub-8", 8).unwrap();
        let bodies: Vec<String> = (0..VecBatch::MAX * 3).map(|i| format!("body {i}")).collect();
        let refs: Vec<&str> = bodies.iter().map(String::as_str).collect();
        st.replace_file("big.txt", 1, 1, "fb", &rows_for("big.txt", &refs))
            .unwrap();
        {
            let mut emb = CountingEmb::raw(8);
            let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(s.misses, VecBatch::MAX * 3);
            assert!(
                emb.max_batch <= VecBatch::MAX,
                "embed_batch received {} texts, bound is {}",
                emb.max_batch,
                VecBatch::MAX
            );
        }
        // warm: zero embeds
        {
            let mut emb = CountingEmb::raw(8);
            rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
            assert_eq!(emb.texts_seen, 0, "warm run must embed nothing");
        }
        // mixed: add new content so hits and misses share pages
        let extra: Vec<String> = (0..VecBatch::MAX + VecBatch::MAX / 2)
            .map(|i| format!("extra body {i}"))
            .collect();
        let refs2: Vec<&str> = extra.iter().map(String::as_str).collect();
        st.replace_file("more.txt", 1, 1, "fm", &rows_for("more.txt", &refs2))
            .unwrap();
        let mut emb = CountingEmb::raw(8);
        rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert!(
            emb.max_batch <= VecBatch::MAX,
            "embed_batch received {} texts on a mixed hit/miss corpus, bound is {}",
            emb.max_batch,
            VecBatch::MAX
        );
    }
}