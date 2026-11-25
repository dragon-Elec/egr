//! The vectors.bin (EGR2) artifact: layout math, atomic writer, header
//! read/validate, and the streaming rebuild paths (S4/S7). One atomic
//! artifact: header + rowids + rows.
//!
//! Layout (all little-endian) — see the module doc in `super`.

use super::{HEADER_FIXED, MAGIC, Store, StoreMeta};
use anyhow::{Result, bail};
use std::io::Write;
use std::path::Path;

pub fn scales_bytes(dim: u32) -> usize {
    (dim as usize) * 4
}
pub(super) fn rowids_bytes(count: u32) -> usize {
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
        bail!(
            "vector file dim {} out of sane range — file corrupt; rerun `egr index`",
            meta.dim
        );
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
    pub const MAX: usize = crate::proto::MAX_VECTORS;
}

/// Per-chunk input text for indexing, delegated to the embedder (m2).
/// The stub uses the raw body; gemma applies its document ceremony
/// (`title: <file> | text: <body>`). Both passes of the streaming rebuild
/// call this so a rebuild is byte-identical.
pub fn chunk_input<E: crate::embedder::Embedder>(e: &E, path: &str, body: &str) -> String {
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
/// Production (`cmd_index`) uses [`super::rebuild_vectors_cached`], which embeds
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
pub(super) fn finish_vectors_file(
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
    //
    // BufWriter, not a raw File (D4): this is one `write_all` per scale, per
    // rowid and then one per `dim`-byte row, and at the SPEC 1M-chunk ceiling
    // that is millions of syscalls of a few hundred bytes. The byte layout is
    // untouched — a BufWriter is a memcpy in front of the same `write` — which
    // is what keeps `vector_file_is_byte_identical_cached_vs_uncached` and the
    // store tests passing unchanged. 1 MiB holds thousands of dim-byte rows,
    // so the per-row writes collapse into a few hundred syscalls and no row
    // straddles a flush in any realistic `dim`.
    let tmp = st.vec_path.with_extension("tmp");
    {
        let f = std::fs::File::create(&tmp)?;
        let mut f = std::io::BufWriter::with_capacity(1 << 20, f);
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
        // Flush the buffer into the fd BEFORE sync_all: sync_all is a barrier on
        // the file's own pages, and bytes still sitting in userspace would
        // reach neither the disk nor the barrier.
        f.flush()?;
        f.get_ref().sync_all()?;
    }
    // Pass 2: quantize from the spill — NO second inference.
    {
        // `append(true)` is unchanged (the file already holds header+scales+
        // rowids); BufWriter here has the same effect on layout and the same
        // need for flush-before-sync.
        let f = std::fs::OpenOptions::new().append(true).open(&tmp)?;
        let mut f = std::io::BufWriter::with_capacity(1 << 20, f);
        let mut sf = std::fs::File::open(spill)?;
        let mut row = vec![0u8; dim * 4];
        // One `qrow` reused for every row instead of allocated per row: the
        // quantization is identical (same bytes, written in the same order),
        // and the per-row `Vec::with_capacity` was `n` allocations at the
        // ceiling. The borrow ends at `write_all`, so reuse changes no byte.
        let mut qrow = vec![0u8; dim];
        for _ in 0..n {
            std::io::Read::read_exact(&mut sf, &mut row)?;
            for i in 0..dim {
                let b = [row[i * 4], row[i * 4 + 1], row[i * 4 + 2], row[i * 4 + 3]];
                let v = f32::from_le_bytes(b);
                let qv = (v / scales[i]).clamp(-1.0, 1.0);
                qrow[i] = ((qv * 127.0).round() as i8) as u8;
            }
            f.write_all(&qrow)?;
        }
        f.flush()?;
        f.get_ref().sync_all()?;
    }
    std::fs::rename(&tmp, &st.vec_path)?;
    let _ = std::fs::remove_file(spill);
    Ok(())
}

/// Rewrite vectors.bin after a drop WITHOUT re-embedding (S7): copy
/// surviving rows from the CURRENT vectors.bin using its in-file rowid map.
/// No embedder call. Scales/dim preserved.
///
/// **Streaming, O(page) RSS.** The previous shape buffered every surviving
/// row into a `Vec<Vec<u8>>` before writing, which — at dim 256 — is ~256 MB
/// of heap at the SPEC 1M-chunk ceiling, on top of the old file still being
/// mmapped (peak ≈ 2× the vector file, plus 24 B/row of `Vec<u8>` header
/// overhead). That violated the standing rule that mmap is the only
/// in-memory copy of the corpus, and it scaled with a ceiling nothing
/// enforced. The rewrite keeps only fixed 8 B/chunk metadata (`surviving`,
/// `new_rowids` — the DB's own size class, 8 MB at that ceiling, defensible)
/// plus one `dim`-byte row buffer, and copies mmap → output one row at a
/// time through a BufWriter.
///
/// Byte-identical to the old buffered path by construction: same header
/// (magic, dim, count), same scales, rowids and rows in the same ascending
/// old-row order, row bytes copied verbatim. Held to a real byte-for-byte
/// comparison by `drop_rebuild_is_byte_identical_to_buffered_reference`.
pub fn rebuild_vectors_from_db(st: &Store) -> Result<()> {
    let vi = crate::search::VectorIndex::open(&st.vec_path)?;
    let dim = vi.dim;
    let old_count = vi.count;
    let scales = vi.scales();

    // Surviving chunk ids: one of the two corpus-sized structures kept in
    // memory, at 8 B per chunk (HashSet<i64>) — the DB's own metadata size
    // class, not the vector file's. A `Vec<Vec<u8>>` of row bytes would be
    // corpus-sized in *vector* bytes and cannot exist in this function:
    // every row goes mmap → BufWriter, one at a time, through the single
    // `row` buffer below.
    let mut stmt = st.db.prepare("SELECT id FROM chunks")?;
    let surviving: std::collections::HashSet<i64> = stmt
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;

    // The rowid map precedes the row data in the EGR2 layout and the header
    // needs the new count first, so collect the surviving rowids in one
    // ascending pass — 8 B per surviving chunk, the same bound as above.
    let mut new_rowids: Vec<i64> = Vec::new();
    for row in 0..old_count {
        let rid = vi.rowid(row)?;
        if surviving.contains(&rid) {
            new_rowids.push(rid);
        }
    }
    let n = new_rowids.len() as u32;

    let tmp = st.vec_path.with_extension("tmp");
    {
        let mut f = std::io::BufWriter::with_capacity(64 * 1024, std::fs::File::create(&tmp)?);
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
        // Row data: copied verbatim from the mmapped old file, always in
        // ascending old-row order (the same order new_rowids was collected
        // in), so the result is byte-identical to the buffered shape this
        // replaced — no dequantize/requantize round trip that could shift a
        // byte. `row` is one dim-byte buffer reused per row; peak RSS for
        // the copy is O(buffer + dim), not O(corpus).
        let mut row = vec![0u8; dim as usize];
        for old_row in 0..old_count {
            let rid = vi.rowid(old_row)?;
            if surviving.contains(&rid) {
                row.copy_from_slice(vi.raw_row(old_row)?);
                f.write_all(&row)?;
            }
        }
        f.flush()?;
        f.get_ref().sync_all()?;
    }
    std::fs::rename(&tmp, &st.vec_path)?;
    Ok(())
}
