//! Storage layer: SQLite (chunks + FTS5/BM25) + mmap-able flat vector file.
//!
//! Design (validated against AFT source analysis, 2026-11-09):
//! - vectors live in a flat `vectors.bin` (header + count*dim u8, row-aligned)
//!   mmap'd at query time; kernel page cache does all memory management.
//! - chunk text/path/mtime live in SQLite; only the top-k winners are resolved
//!   to text after the vector scan. FTS5 gives us BM25 with zero extra deps.
//! - per-dim int8 calibration scales are stored in the header, not the DB —
//!   they are meaningless without the vector file they belong to.

use anyhow::{bail, Context, Result};
use rusqlite::Connection;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// Vector file header (little-endian):
///   magic:      [u8;4]  "SMQ1"
///   dim:        u32
///   count:      u32
///   reserved:   [u8;16]
///   scales:     dim * f32   (per-dim max-abs calibration, fp32)
///   vectors:    count * dim * u8   (row i starts at offset 40 + dim*4 + i*dim)
pub const HEADER_MAGIC: &[u8; 4] = b"SMQ1";
pub const HEADER_RESERVED: usize = 16;
pub const HEADER_FIXED: usize = 4 + 4 + 4 + HEADER_RESERVED; // 28
pub const HEADER_SCALES_OFF: usize = 28;

#[derive(Debug, Clone, PartialEq)]
pub struct StoreMeta {
    pub dim: u32,
    pub count: u32,
    pub model_id: String, // model identity that produced these vectors
}

pub struct Store {
    pub db: Connection,
    pub dir: PathBuf,
    pub vec_path: PathBuf,
}

impl Store {
    /// Open or create the store under `<root>/semq/`.
    pub fn open(root: &Path, model_id: &str, dim: u32) -> Result<Self> {
        let dir = root.join("semq");
        std::fs::create_dir_all(&dir)?;
        let db_path = dir.join("index.db");
        let vec_path = dir.join("vectors.bin");
        let db = Connection::open(&db_path)?;
        Self::init(&db, model_id, dim)?;
        Ok(Self { db, dir, vec_path })
    }

    fn init(db: &Connection, model_id: &str, dim: u32) -> Result<()> {
        db.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS meta(
                 key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS chunks(
                 id INTEGER PRIMARY KEY,
                 path TEXT NOT NULL,           -- absolute path
                 start_line INTEGER NOT NULL,   -- 1-based, inclusive
                 end_line INTEGER NOT NULL,
                 mtime INTEGER NOT NULL,
                 size INTEGER NOT NULL,
                 hash TEXT NOT NULL);           -- blake3 of chunk content
             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 body, tokenize='porter unicode61');
             CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);",
        )?;
        // Model swap => incompatible vectors: refuse rather than silently mix.
        let existing_model: Option<String> = db
            .query_row("SELECT value FROM meta WHERE key='model'", [], |r| {
                r.get(0)
            })
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                e => Err(e),
            })?;
        let existing_dim: Option<u32> = db
            .query_row("SELECT value FROM meta WHERE key='dim'", [], |r| {
                r.get::<_, String>(0)
            })
            .map(|s| s.parse().ok())
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                e => Err(e),
            })?;
        match (existing_model.as_deref(), existing_dim) {
            (None, _) => {
                db.execute(
                    "INSERT INTO meta(key,value) VALUES ('model',?1),('dim',?2)",
                    rusqlite::params![model_id, dim.to_string()],
                )?;
            }
            (Some(m), Some(d)) if m == model_id && d == dim => {}
            (Some(m), Some(d)) => {
                bail!(
                    "index built with model '{m}' dim {d}; refusing to mix with '{model_id}' dim {dim}. \
                     Run `semq index --force` against the same root to rebuild."
                )
            }
            _ => bail!("corrupt meta table: model/dim mismatch"),
        }
        Ok(())
    }

    /// Append chunk rows (transactional). `fts_bodies` parallel to chunks.
    /// Returns the assigned chunk ids.
    pub fn insert_chunks(&mut self, rows: &[ChunkRow]) -> Result<Vec<i64>> {
        let tx = self.db.transaction()?;
        let mut ids = Vec::with_capacity(rows.len());
        let mut ins = tx.prepare(
            "INSERT INTO chunks(path,start_line,end_line,mtime,size,hash)
             VALUES (?1,?2,?3,?4,?5,?6)")?;
        let mut fts = tx.prepare(
            "INSERT INTO chunks_fts(rowid, body) VALUES (?1, ?2)")?;
        for r in rows {
            ins.execute(rusqlite::params![
                r.path, r.start_line, r.end_line, r.mtime, r.size, r.hash
            ])?;
            let id = tx.last_insert_rowid();
            ids.push(id);
            fts.execute(rusqlite::params![id, r.body])?;
        }
        drop(ins);
        drop(fts);
        tx.commit()?;
        Ok(ids)
    }

    /// Delete all chunks for a path (re-index and drop). Returns rows removed.
    pub fn delete_path(&mut self, path: &str) -> Result<usize> {
        let tx = self.db.transaction()?;
        let n = {
            let mut ids = tx.prepare("SELECT id FROM chunks WHERE path=?1")?;
            let rows: Vec<i64> = {
                let mut it = ids.query(rusqlite::params![path])?;
                let mut v = Vec::new();
                while let Some(row) = it.next()? {
                    v.push(row.get(0)?);
                }
                v
            };
            drop(ids);
            let mut del = tx.prepare("DELETE FROM chunks WHERE path=?1")?;
            del.execute(rusqlite::params![path])?;
            drop(del);
            let mut ftsdel = tx.prepare("DELETE FROM chunks_fts WHERE rowid=?1")?;
            let rows_len = rows.len();
            for id in rows {
                ftsdel.execute(rusqlite::params![id])?;
            }
            rows_len
        };
        tx.commit()?;
        Ok(n)
    }

    pub fn count(&self) -> Result<u64> {
        Ok(self
            .db
            .query_row("SELECT count(*) FROM chunks", [], |r| r.get::<_, i64>(0))?
            as u64)
    }

    /// Resolve chunk ids (post-scan) to display rows.
    pub fn resolve(&self, ids: &[i64]) -> Result<Vec<ResolvedChunk>> {
        let mut out = Vec::with_capacity(ids.len());
        let mut stmt = self.db.prepare_cached(
            "SELECT id, path, start_line, end_line FROM chunks WHERE id=?1")?;
        for &id in ids {
            let r = stmt.query_row(rusqlite::params![id], |row| {
                Ok(ResolvedChunk {
                    id: row.get(0)?,
                    path: row.get(1)?,
                    start_line: row.get(2)?,
                    end_line: row.get(3)?,
                })
            });
            if let Ok(rc) = r {
                out.push(rc);
            }
        }
        Ok(out)
    }

    pub fn chunk_body(&self, id: i64) -> Result<String> {
        // Body lives only in FTS (content=''); pull via FTS rowid.
        Ok(self.db.query_row(
            "SELECT body FROM chunks_fts WHERE rowid=?1",
            rusqlite::params![id],
            |r| r.get(0),
        )?)
    }
}

pub struct ChunkRow {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub mtime: i64,
    pub size: i64,
    pub hash: String,
    pub body: String,
}

pub struct ResolvedChunk {
    pub id: i64,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
}

// ---------------------------------------------------------------------------
// Vector file: header + scales + rows
// ---------------------------------------------------------------------------

/// Write a fresh vector file for `vectors` (f32 rows), int8-quantized with
/// per-dim calibration. Rewrites the whole file (v1: full rebuild semantics).
pub fn write_vectors(
    path: &Path,
    dim: u32,
    rows: &[Vec<f32>],
    model_id: &str,
) -> Result<()> {
    let n = rows.len() as u32;
    let mut scales = vec![0f32; dim as usize];
    for r in rows {
        for (i, v) in r.iter().enumerate().take(dim as usize) {
            scales[i] = scales[i].max(v.abs());
        }
    }
    // avoid div-by-zero on dead dims
    for s in scales.iter_mut() {
        if *s == 0.0 {
            *s = 1.0;
        }
    }
    let mut buf: Vec<u8> = Vec::with_capacity(scales_bytes(dim) + (n as usize) * (dim as usize));
    buf.extend_from_slice(HEADER_MAGIC);
    buf.extend_from_slice(&dim.to_le_bytes());
    buf.extend_from_slice(&n.to_le_bytes());
    buf.extend_from_slice(&[0u8; HEADER_RESERVED]);
    for s in &scales {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    for r in rows {
        for i in 0..dim as usize {
            let s = scales[i];
            let v = (r[i] / s).clamp(-1.0, 1.0);
            // symmetric int8: [-127,127]
            let q = (v * 127.0).round() as i8;
            buf.push(q as u8);
        }
    }
    // atomicity: write temp then rename
    let tmp = path.with_extension("bin.tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&buf)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    // model identity sidecar in DB, but keep file self-describing too:
    // magic,dim,count + scales are enough; model id enforced via DB meta.
    let _ = model_id;
    Ok(())
}

pub fn scales_bytes(dim: u32) -> usize {
    (dim as usize) * 4
}

pub fn data_offset(dim: u32, index: u32) -> usize {
    HEADER_FIXED + scales_bytes(dim) + (index as usize) * (dim as usize)
}

pub fn read_meta(path: &Path) -> Result<StoreMeta> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hdr = [0u8; HEADER_FIXED];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != HEADER_MAGIC {
        bail!("not a semq vector file (bad magic)");
    }
    let dim = u32::from_le_bytes(hdr[4..8].try_into()?);
    let count = u32::from_le_bytes(hdr[8..12].try_into()?);
    let _ = Seek::seek(&mut f, SeekFrom::Start(0)); // silence unused import
    Ok(StoreMeta {
        dim,
        count,
        model_id: String::new(), // authoritative copy lives in DB meta
    })
}
