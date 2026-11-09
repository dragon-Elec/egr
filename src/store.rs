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
             CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);",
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
    pub fn file_unchanged(&self, path: &str, size: i64, mtime: i64) -> Result<bool> {
        let n: i64 = self.db.query_row(
            "SELECT count(*) FROM chunks WHERE path=?1 AND size=?2 AND mtime=?3",
            rusqlite::params![path, size, mtime],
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
        tx.commit()?;
        Ok(())
    }

    /// Prune indexed files that no longer exist under `prefix`. Returns rows
    /// removed. Errors propagate (never silent).
    pub fn prune_missing_under(&mut self, prefix: &str) -> Result<usize> {
        let paths: Vec<String> = {
            let mut stmt = self.db.prepare("SELECT DISTINCT path FROM chunks WHERE path LIKE ?1")?;
            let rows: Vec<rusqlite::Result<String>> = stmt
                .query_map([format!("{prefix}%")], |r| r.get(0))?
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
        tx.commit()?;
        Ok(n)
    }

    pub fn drop_all(&mut self) -> Result<usize> {
        let n = self.count()? as usize;
        self.db.execute("DELETE FROM chunks", [])?;
        self.db.execute("DELETE FROM chunks_fts", [])?;
        Ok(n)
    }

    pub fn count(&self) -> Result<u64> {
        Ok(self.db.query_row("SELECT count(*) FROM chunks", [], |r| r.get::<_, i64>(0))? as u64)
    }

    pub fn all_chunk_bodies(&self) -> Result<Vec<(i64, String)>> {
        let mut stmt = self.db.prepare(
            "SELECT c.id, f.body FROM chunks_fts f
             JOIN chunks c ON c.id = f.rowid ORDER BY c.id",
        )?;
        let rows: Vec<rusqlite::Result<(i64, String)>> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect();
        rows.into_iter().collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
    }

    pub fn ids_under_prefix(&self, prefix: &str) -> Result<Vec<i64>> {
        let mut stmt = self.db.prepare("SELECT id FROM chunks WHERE path LIKE ?1")?;
        let rows: Vec<rusqlite::Result<i64>> = stmt
            .query_map([format!("{prefix}%")], |r| r.get(0))?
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

#[derive(Clone)]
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
