//! Vector scan over the EGR2 artifact (mmap'd) + RRF fusion.
//!
//! Quantization contract (mirrors store::write_vectors):
//!   encode: q = round((v/scale).clamp(-1,1) * 127) as i8
//!   decode: v = (byte as i8) as f32 / 127 * scale
//! A sign or scale error here inverts retrieval *silently* — regression
//! tests assert signed roundtrip (REVIEW.md B1).
//!
//! Bounds: `open` validates exact file size before any slicing (N1) —
//! scan can never panic on truncated files, it errors at open.

use crate::store::{row_offset, scales_bytes, validate, HEADER_FIXED};
use anyhow::Result;
use memmap2::Mmap;
use std::path::Path;

pub struct VectorIndex {
    mmap: Mmap,
    pub dim: u32,
    pub count: u32,
    rowids_off: usize,
}

impl std::fmt::Debug for VectorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorIndex")
            .field("dim", &self.dim)
            .field("count", &self.count)
            .finish()
    }
}

impl VectorIndex {
    pub fn open(path: &Path) -> Result<Self> {
        let meta = validate(path)?;
        let f = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&f)? };
        Ok(Self {
            mmap,
            dim: meta.dim,
            count: meta.count,
            rowids_off: HEADER_FIXED + scales_bytes(meta.dim),
        })
    }

    /// Row i -> DB chunk id (explicit map inside the file; never arithmetic — B2).
    pub fn rowid(&self, row: u32) -> Result<i64> {
        anyhow::ensure!(row < self.count, "row {row} out of range");
        let off = self.rowids_off + (row as usize) * 8;
        let b = &self.mmap[off..off + 8];
        Ok(i64::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn scales(&self) -> Vec<f32> {
        self.mmap[HEADER_FIXED..HEADER_FIXED + scales_bytes(self.dim)]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// Raw int8 row bytes for row `row` (S7 drop rebuild).
    pub fn raw_row(&self, row: u32) -> Result<&[u8]> {
        anyhow::ensure!(row < self.count, "row {row} out of range");
        let base = row_offset(self.dim, self.count, row);
        Ok(&self.mmap[base..base + self.dim as usize])
    }

    /// Dequantized row (diagnostics + regression tests). Only caller is
    /// the B1 signed-decode regression test — `#[cfg(test)]` so the d1
    /// dead-code warning cannot invite its deletion (REVIEW-r5 U5):
    /// deleting this silently defangs the test for the worst bug in the
    /// series.
    #[cfg(test)]
    pub fn dequant_row(&self, row: u32) -> Result<Vec<f32>> {
        anyhow::ensure!(row < self.count, "row {row} out of range");
        let dim = self.dim as usize;
        let scales = self.scales();
        let base = row_offset(self.dim, self.count, row);
        let bytes = &self.mmap[base..base + dim];
        Ok((0..dim)
            .map(|i| (bytes[i] as i8) as f32 / 127.0 * scales[i])
            .collect())
    }

    /// Exact cosine scan. O(n) top-k selection + O(k log k) final sort —
    /// never a full O(n log n) sort (REVIEW.md §8). Results carry the DB
    /// chunk id (resolved via the in-file rowid map).
    pub fn scan(&self, query: &[f32], top_k: usize) -> Result<Vec<(i64, f32)>> {
        self.scan_inner(query, top_k, None)
    }

    /// Shared scoring core for scan/scan_scoped — one loop, no drift (U1).
    /// `allowed == None` scores every row.
    fn scan_inner(
        &self,
        query: &[f32],
        top_k: usize,
        allowed: Option<&std::collections::HashSet<i64>>,
    ) -> Result<Vec<(i64, f32)>> {
        let dim = self.dim as usize;
        anyhow::ensure!(query.len() == dim, "query dim {} != index dim {}", query.len(), dim);
        let scales = self.scales();
        let base = row_offset(self.dim, self.count, 0);
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(self.count as usize);
        for row in 0..self.count {
            // U1: membership check skips the dot product for out-of-scope
            // rows; traversal itself stays O(n) in rowid lookups.
            if let Some(allowed) = allowed {
                let rid = self.rowid(row)?;
                if !allowed.contains(&rid) {
                    continue;
                }
            }
            let off = base + (row as usize) * dim;
            let bytes = &self.mmap[off..off + dim];
            let mut dot = 0f32;
            let mut vn = 0f32;
            for i in 0..dim {
                // two's-complement decode, symmetric int8 (B1)
                let v = (bytes[i] as i8) as f32 / 127.0 * scales[i];
                dot += query[i] * v;
                vn += v * v;
            }
            if vn > 0.0 {
                scored.push((row, dot / vn.sqrt()));
            }
        }
        let k = top_k.min(scored.len());
        if k == 0 {
            return Ok(Vec::new());
        }
        scored.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(k);
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0)) // deterministic tie-break (RRF note)
        });
        let mut out = Vec::with_capacity(k);
        for (row, s) in scored {
            out.push((self.rowid(row)?, s));
        }
        Ok(out)
    }

    /// Scope-aware scan (T3/T7): skip out-of-scope rows BEFORE scoring —
    /// avoids the dot product + allocation per out-of-scope row (U1:
    /// traversal is still O(n) in rowid lookups, NOT O(in-scope); the
    /// sorted-rowid jump index is deferred to milestone 2). `allowed` is
    /// the set of DB chunk ids in scope.
    pub fn scan_scoped(
        &self,
        query: &[f32],
        top_k: usize,
        allowed: &std::collections::HashSet<i64>,
    ) -> Result<Vec<(i64, f32)>> {
        // U1: traversal is O(n) rowid lookups; only the dot product is
        // skipped for out-of-scope rows. NOT O(in-scope) — see the sorted
        // rowid index in the milestone-2 plan for that.
        self.scan_inner(query, top_k, Some(allowed))
    }

}

/// Reciprocal-rank fusion. Ranks only; k=60 standard. Tie-break by id so
/// ordering is deterministic by construction (reviewer's checked-clean
/// made contractual).
/// Reciprocal rank fusion. `weights` scales each leg's contribution:
/// a leg with weight 0 cannot enter the result at all. Weights matter
/// because an over-fetching lexical leg on a small corpus returns a hit
/// for almost any query, and equal-weight RRF then ranks BM25 junk above
/// a genuine vector match sitting at rank 15.
pub fn rrf_weighted(
    vec_hits: &[(i64, f32)],
    lex_hits: &[(i64, f32)],
    top_k: usize,
    vec_weight: f32,
    lex_weight: f32,
) -> Vec<(i64, f32)> {
    let mut score: std::collections::HashMap<i64, f32> = std::collections::HashMap::new();
    const K: f32 = 60.0;
    for (rank, (id, _)) in vec_hits.iter().enumerate() {
        if vec_weight > 0.0 {
            *score.entry(*id).or_insert(0.0) += vec_weight / (K + rank as f32 + 1.0);
        }
    }
    for (rank, (id, _)) in lex_hits.iter().enumerate() {
        if lex_weight > 0.0 {
            *score.entry(*id).or_insert(0.0) += lex_weight / (K + rank as f32 + 1.0);
        }
    }
    let mut out: Vec<(i64, f32)> = score.into_iter().collect();
    out.sort_by(|x, y| {
        y.1.partial_cmp(&x.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.0.cmp(&y.0))
    });
    out.truncate(top_k);
    out
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::write_vectors;

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("egr-test-{tag}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// B1 regression: signed values decode with correct sign and magnitude.
    /// The old biased-unsigned decode turned -1.0 into +0.0118 and 0.0
    /// into -1.0, and the one-hot test stayed green through it.
    #[test]
    fn quantization_roundtrip_signed() {
        let dir = tmpdir("signed");
        let path = dir.join("vectors.bin");
        let dim = 8u32;
        let v0 = vec![1.0, -1.0, 0.5, -0.25, 0.75, -0.125, 0.0625, -0.0625];
        let v1 = vec![-1.0, 1.0, -0.5, 0.25, -0.75, 0.125, -0.0625, 0.0625];
        let rows = vec![v0.clone(), v1.clone()];
        write_vectors(&path, dim, &rows, &[101, 202], "test").unwrap();
        let idx = VectorIndex::open(&path).unwrap();
        for (i, want) in rows.iter().enumerate() {
            let got = idx.dequant_row(i as u32).unwrap();
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w).abs() <= 1.0 / 127.0 + 1e-6, "row {i}: {got:?} vs {want:?}");
            }
        }
        assert_eq!(idx.rowid(0).unwrap(), 101);
        assert_eq!(idx.rowid(1).unwrap(), 202);
        let top = idx.scan(&v0, 2).unwrap();
        assert_eq!(top[0].0, 101, "query=v0 must rank row0 first: {top:?}");
        let top = idx.scan(&v1, 2).unwrap();
        assert_eq!(top[0].0, 202, "query=v1 must rank row1 first: {top:?}");
    }

    #[test]
    fn scan_scoped_only_returns_allowed() {
        let dir = tmpdir("scopedscore");
        let path = dir.join("vectors.bin");
        let dim = 4u32;
        let rows = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
        ];
        write_vectors(&path, dim, &rows, &[10, 20, 30], "test").unwrap();
        let idx = VectorIndex::open(&path).unwrap();
        let mut allowed = std::collections::HashSet::new();
        allowed.insert(20);
        let res = idx.scan_scoped(&[0.0, 1.0, 0.0, 0.0], 5, &allowed).unwrap();
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].0, 20);
    }

    /// N1 regression: truncated file must error at open, not panic in scan.
    #[test]
    fn truncated_file_errors_not_panics() {
        let dir = tmpdir("trunc");
        let path = dir.join("vectors.bin");
        let dim = 64u32;
        let rows: Vec<Vec<f32>> = (0..4).map(|_| vec![0.25f32; dim as usize]).collect();
        write_vectors(&path, dim, &rows, &[1, 2, 3, 4], "test").unwrap();
        // truncate to 38 bytes
        let full = std::fs::read(&path).unwrap();
        std::fs::write(&path, &full[..38]).unwrap();
        let r = VectorIndex::open(&path);
        assert!(r.is_err(), "open must fail on truncated file");
        let msg = r.unwrap_err().to_string();
        assert!(msg.contains("truncated") || msg.contains("corrupt"), "msg: {msg}");
    }

    /// B2 regression: rowids need not be dense or start at 1.
    #[test]
    fn sparse_rowids_map_correctly() {
        let dir = tmpdir("sparse");
        let path = dir.join("vectors.bin");
        let dim = 4u32;
        let rows = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
        // rowids with a gap — like after a delete
        write_vectors(&path, dim, &rows, &[7, 42], "test").unwrap();
        let idx = VectorIndex::open(&path).unwrap();
        let top = idx.scan(&[0.0, 1.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(top[0].0, 42, "second row must map to rowid 42: {top:?}");
    }
}
