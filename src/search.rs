//! Hybrid search: mmap'd int8 vector scan (exact, brute-force) + SQLite FTS5
//! BM25, reciprocal-rank fusion. The scan reads vectors.bin directly — the
//! kernel page cache is the only "index in RAM", evictable under pressure.

use crate::store::{read_meta, scales_bytes, HEADER_FIXED};
use anyhow::Result;
use memmap2::Mmap;
use std::path::Path;



pub struct VectorIndex {
    mmap: Mmap,
    pub dim: u32,
    pub count: u32,
}

impl VectorIndex {
    pub fn open(path: &Path) -> Result<Self> {
        let f = std::fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&f)? };
        let meta = read_meta(path)?;
        Ok(Self {
            mmap,
            dim: meta.dim,
            count: meta.count,
        })
    }

    /// Exact cosine scan of every row against `query` (f32, dim-matched).
    /// Returns (row_index, score) top-k, best first.
    pub fn scan(&self, query: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        let dim = self.dim as usize;
        assert_eq!(query.len(), dim, "query dim mismatch");
        let scales_off = HEADER_FIXED;
        let scales: Vec<f32> = self.mmap[scales_off..scales_off + scales_bytes(self.dim)]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let base = HEADER_FIXED + scales_bytes(self.dim);
        // dequantize query to int8-space and do integer dot products:
        // score = sum(q8[i]*v8[i]) / (127*127) / |q| / |v|
        // v1 keeps it simple: float dot on dequantized rows (fast enough at
        // our scale; SIMD-integer kernel is a milestone-3 optimization).
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(self.count as usize);
        for row in 0..self.count {
            let off = base + (row as usize) * dim;
            let bytes = &self.mmap[off..off + dim];
            let mut dot = 0f32;
            let mut vn = 0f32;
            for i in 0..dim {
                let v = (bytes[i] as f32 - 127.5) / 127.5 * scales[i];
                dot += query[i] * v;
                vn += v * v;
            }
            if vn > 0.0 {
                scored.push((row, dot / vn.sqrt()));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }
}

/// Reciprocal-rank fusion of two ranked id lists.
/// `k=60` is the standard RRF constant — ranks matter, raw scores don't.
pub fn rrf(a: &[(i64, f32)], b: &[(i64, f32)], top_k: usize) -> Vec<(i64, f32)> {
    let mut score: std::collections::HashMap<i64, f32> = std::collections::HashMap::new();
    const K: f32 = 60.0;
    for (rank, (id, _)) in a.iter().enumerate() {
        *score.entry(*id).or_insert(0.0) += 1.0 / (K + rank as f32 + 1.0);
    }
    for (rank, (id, _)) in b.iter().enumerate() {
        *score.entry(*id).or_insert(0.0) += 1.0 / (K + rank as f32 + 1.0);
    }
    let mut out: Vec<(i64, f32)> = score.into_iter().collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out.truncate(top_k);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::write_vectors;

    #[test]
    fn roundtrip_scan() {
        let dir = std::env::temp_dir().join("semq-test-vec");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("vectors.bin");
        let dim = 16u32;
        let rows: Vec<Vec<f32>> = (0..8)
            .map(|i| {
                let mut v = vec![0f32; dim as usize];
                v[i as usize] = 1.0;
                v
            })
            .collect();
        write_vectors(&path, dim, &rows, "test").unwrap();
        let idx = VectorIndex::open(&path).unwrap();
        let mut q = vec![0f32; dim as usize];
        q[3] = 1.0;
        let top = idx.scan(&q, 3);
        assert_eq!(top[0].0, 3);
    }
}
