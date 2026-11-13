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

use crate::store::{HEADER_FIXED, row_offset, scales_bytes, validate};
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
        anyhow::ensure!(
            query.len() == dim,
            "query dim {} != index dim {}",
            query.len(),
            dim
        );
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

/// The lexical (BM25) leg on its own: run the sanitized FTS5 MATCH and return
/// `(chunk_id, bm25)` best-first.
///
/// Lives here rather than inline in `cmd_search` because it is the ONLY leg
/// that works without a backend, and it must stay that way: `--vector-weight 0`
/// (and any future lexical-only caller) reaches it through
/// `Store::open_existing` with no embedder constructed at all. A test can
/// therefore drive the real SQL against a real DB without a model — see
/// `lexical_leg_runs_without_a_backend`.
///
/// `scope` filters to a path (exactly, or under it) in the WHERE clause
/// (S2+S3+R4) rather than by filtering rows afterwards, so LIMIT still yields
/// `limit` in-scope rows.
pub fn lexical_hits(
    db: &rusqlite::Connection,
    fts_match: &str,
    scope: Option<&str>,
    limit: usize,
) -> Result<Vec<(i64, f32)>> {
    // §9.7: sanitize into quoted prefix tokens so punctuation cannot become
    // FTS5 syntax. A query with no word characters skips the lexical leg
    // rather than erroring.
    if fts_match.is_empty() {
        return Ok(Vec::new());
    }
    let (sql, params_dyn): (&str, Vec<Box<dyn rusqlite::ToSql>>) = match scope {
        Some(abs) => (
            "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts \
             JOIN chunks c ON c.id = chunks_fts.rowid \
             WHERE chunks_fts MATCH ?1 \
             AND (c.path = ?2 OR c.path LIKE ?3 ESCAPE '~') \
             ORDER BY rank LIMIT ?4",
            vec![
                Box::new(fts_match.to_string()),
                Box::new(abs.to_string()),
                Box::new(format!("{}{}", crate::store::escape_like(abs), "/%")),
                Box::new((limit) as i64),
            ],
        ),
        None => (
            "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts \
             JOIN chunks c ON c.id = chunks_fts.rowid \
             WHERE chunks_fts MATCH ?1 ORDER BY rank LIMIT ?2",
            vec![Box::new(fts_match.to_string()), Box::new((limit) as i64)],
        ),
    };
    let mut stmt = db.prepare(sql)?;
    let param_refs: Vec<&dyn rusqlite::ToSql> = params_dyn.iter().map(|b| b.as_ref()).collect();
    let rows: Vec<rusqlite::Result<(i64, f32)>> = stmt
        .query_map(param_refs.as_slice(), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f32>(1)?))
        })?
        .collect();
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        out.push(row?); // propagate SQL errors (M1)
    }
    Ok(out)
}

/// Reciprocal-rank fusion. Ranks only; k=60 standard. Tie-break by id so
/// ordering is deterministic by construction (reviewer's checked-clean
/// made contractual).
/// Weighted variant: `weights` scales each leg's contribution: a leg with
/// weight 0 cannot enter the result at all. Weights matter because an
/// over-fetching lexical leg on a small corpus returns a hit for almost any
/// query, and equal-weight RRF then ranks BM25 junk above a genuine vector
/// match sitting at rank 15.
///
/// The fused number is fusion BOOKKEEPING, not relevance: `Σ w/(60+rank)`
/// means a rank-1 hit found by one leg (0.0164) can score below a mediocre
/// rank-8 hit found by both legs (0.0303). Callers must not threshold on it.
/// The per-leg ranks and the raw leg scores are reported alongside so an
/// agent can judge a hit on the evidence instead (see `SearchResult` docs in
/// main.rs). Weights and K are unchanged — only what is REPORTED changed.
#[derive(Clone, Copy, Debug)]
pub struct FusedHit {
    pub id: i64,
    /// RRF bookkeeping Σ w/(60+rank) over the legs that returned this chunk.
    /// DO NOT THRESHOLD on this — see the doc comment above.
    pub rrf: f32,
    /// 1-based rank in the vector leg, or None when the leg missed it.
    pub leg_vec: Option<usize>,
    /// 1-based rank in the lexical (BM25) leg, or None when the leg missed it.
    pub leg_lex: Option<usize>,
}

pub fn rrf_weighted(
    vec_hits: &[(i64, f32)],
    lex_hits: &[(i64, f32)],
    top_k: usize,
    vec_weight: f32,
    lex_weight: f32,
) -> Vec<FusedHit> {
    let mut score: std::collections::HashMap<i64, f32> = std::collections::HashMap::new();
    let mut leg_vec: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    let mut leg_lex: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    const K: f32 = 60.0;
    for (rank, (id, _)) in vec_hits.iter().enumerate() {
        if vec_weight > 0.0 {
            *score.entry(*id).or_insert(0.0) += vec_weight / (K + rank as f32 + 1.0);
            leg_vec.entry(*id).or_insert(rank + 1);
        }
    }
    for (rank, (id, _)) in lex_hits.iter().enumerate() {
        if lex_weight > 0.0 {
            *score.entry(*id).or_insert(0.0) += lex_weight / (K + rank as f32 + 1.0);
            leg_lex.entry(*id).or_insert(rank + 1);
        }
    }
    let mut out: Vec<(i64, f32)> = score.into_iter().collect();
    out.sort_by(|x, y| {
        y.1.partial_cmp(&x.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.0.cmp(&y.0))
    });
    out.truncate(top_k);
    out.into_iter()
        .map(|(id, rrf)| FusedHit {
            id,
            rrf,
            leg_vec: leg_vec.get(&id).copied(),
            leg_lex: leg_lex.get(&id).copied(),
        })
        .collect()
}

/// Post-fusion per-file diversity cap: walk the fused list in rank order,
/// keep at most `cap` rows per path; then backfill from the overflow (also in
/// rank order) so the output still has `k` rows. `cap == 0` disables the cap
/// (identity). Returns (selected, dropped_by_cap_before_backfill) — the count
/// is what the cap removed BEFORE backfill restores them, i.e. the number of
/// rows that moved down the list to make room for other files.
pub fn per_file_cap(
    fused: &[FusedHit],
    path_of: impl Fn(i64) -> Option<String>,
    cap: usize,
) -> (Vec<FusedHit>, usize) {
    if cap == 0 {
        return (fused.to_vec(), 0);
    }
    let mut per_path: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut kept = Vec::with_capacity(fused.len());
    let mut overflow = Vec::new();
    let mut suppressed = 0usize;
    for hit in fused {
        let Some(p) = path_of(hit.id) else {
            // Unknown path: keep the row (an unmappable id is an error the
            // caller surfaces separately) but never let it block the cap.
            kept.push(*hit);
            continue;
        };
        let c = per_path.entry(p).or_insert(0);
        if *c < cap {
            *c += 1;
            kept.push(*hit);
        } else {
            suppressed += 1;
            overflow.push(*hit);
        }
    }
    // Backfill: the cap must not cost recall — rows the cap pushed out come
    // back at the tail, in fused rank order.
    kept.extend(overflow);
    (kept, suppressed)
}

/// Case-insensitive substring search that returns a BYTE offset valid in
/// `hay`. Char-wise so Unicode case expansion cannot desync offsets.
fn find_ci(hay: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return None;
    }
    let nc: Vec<char> = needle.chars().flat_map(|c| c.to_lowercase()).collect();
    if nc.is_empty() {
        return None;
    }
    for (start, _) in hay.char_indices() {
        let mut it = hay[start..].chars().flat_map(|c| c.to_lowercase());
        if it.by_ref().take(nc.len()).eq(nc.iter().copied()) {
            return Some(start);
        }
    }
    None
}

/// A single match preview for `--detail snippet`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchSnippet {
    /// ABSOLUTE line number in the file (chunk start + offset within chunk).
    pub line: u32,
    /// Single line, hard-capped 160 chars, `…` elision when trimmed.
    pub text: String,
    /// false = the text centres on a real query-term occurrence (a locator).
    /// true = vector-only hit: the text is a preview (first non-blank line),
    /// NOT a locator for the matched semantics.
    pub synthetic: bool,
}

const SNIPPET_MAX: usize = 160;

/// Term-centred snippet for a lexical hit: find the first case-insensitive
/// occurrence of any query token in the body, take ~160 chars around it,
/// elide with `…`. `line` is the absolute line of the centred line.
/// FTS5's `snippet()` is not available on this read path (body comes from the
/// FTS table but we need our own window + absolute line math anyway).
pub fn lexical_snippet(body: &str, start_line: u32, tokens: &[String]) -> MatchSnippet {
    // Case-insensitive first occurrence of any token (earliest offset wins;
    // at the same offset the longer token). Byte-safe: comparison is per
    // char, because `str::to_lowercase` can change byte lengths and would
    // corrupt offsets computed against the lowercased copy.
    let mut tokens_sorted: Vec<&String> = tokens.iter().collect();
    tokens_sorted.sort_by_key(|t| std::cmp::Reverse(t.len()));
    let mut best: Option<(usize, usize)> = None; // (byte offset, token len)
    for t in tokens_sorted {
        if t.is_empty() {
            continue;
        }
        if let Some(pos) = find_ci(body, t) {
            match best {
                Some((p, l)) if p < pos || (p == pos && l >= t.len()) => {}
                _ => best = Some((pos, t.len())),
            }
        }
    }
    match best {
        Some((pos, _len)) => {
            // Centre a window on the match.
            let window = SNIPPET_MAX.saturating_sub(1); // room for one ellipsis
            let half = window / 2;
            let start = pos.saturating_sub(half);
            // Clamp start to a char boundary.
            let mut start = start;
            while start > 0 && !body.is_char_boundary(start) {
                start -= 1;
            }
            let mut end = (start + window).min(body.len());
            while end < body.len() && !body.is_char_boundary(end) {
                end += 1;
            }
            let mut text: String = body[start..end]
                .chars()
                .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
                .collect();
            let lead = start > 0;
            let trail = end < body.len();
            if lead {
                text.insert(0, '…');
            }
            if trail {
                text.push('…');
            }
            // Absolute line number of the centred line.
            let line_no = body[..pos].matches('\n').count() as u32 + start_line;
            MatchSnippet {
                line: line_no,
                text,
                synthetic: false,
            }
        }
        None => {
            // Lexical hit whose body does not literally contain a query token
            // (porter stems differ from surface tokens). Fall back to the
            // vector-only preview shape and mark it synthetic.
            preview_snippet(body, start_line)
        }
    }
}

/// Preview snippet for a vector-only hit: first non-blank body line, hard
/// cap 160 chars. `synthetic: true` — this is a preview, not a locator.
pub fn preview_snippet(body: &str, start_line: u32) -> MatchSnippet {
    let raw = body.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let mut text: String = raw.chars().take(SNIPPET_MAX).collect();
    if raw.chars().count() > SNIPPET_MAX {
        text.push('…');
    }
    MatchSnippet {
        line: start_line,
        text,
        synthetic: true,
    }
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
                assert!(
                    (g - w).abs() <= 1.0 / 127.0 + 1e-6,
                    "row {i}: {got:?} vs {want:?}"
                );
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
        assert!(
            msg.contains("truncated") || msg.contains("corrupt"),
            "msg: {msg}"
        );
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

    // ---- search-result-shape tests (spec: judge a hit in one call) --------

    /// THE regression that motivates `legs`: RRF alone ranks a mediocre
    /// both-legs hit above a perfect vector-only hit. The reported evidence
    /// must distinguish them so callers never threshold on `rrf`.
    #[test]
    fn rrf_keeps_legs_separately() {
        let vec_hits = vec![(1i64, 0.9f32), (3, 0.5)];
        let lex_hits = vec![(2i64, 4.2f32)];
        let fused = rrf_weighted(&vec_hits, &lex_hits, 10, 1.0, 1.0);
        let by = |id: i64| fused.iter().find(|h| h.id == id).unwrap();
        // id 1: vector rank 1 only. id 2: lexical rank 1 only.
        // id 3: vector rank 2 only (stand-in for "weak single-leg" hit).
        // Median-expectation check the spec measured: a rank-1 single-leg
        // hit (1/61 = 0.0164) must score BELOW a hypothetical rank-8
        // both-legs hit (2/68 = 0.0294) — i.e. rrf alone lies.
        let both_legs = rrf_weighted(&[(9i64, 0.1)], &[(9, 0.1)], 10, 1.0, 1.0);
        // Force the rank-8 shape: 7 lex hits above id 9.
        let mut lex = Vec::new();
        for i in 0..7i64 {
            lex.push((100 + i, 1.0));
        }
        lex.push((9, 0.1));
        let both = rrf_weighted(&[(9i64, 0.1)], &lex, 10, 1.0, 1.0);
        let b = both.iter().find(|h| h.id == 9).unwrap();
        assert_eq!(b.leg_vec, Some(1));
        assert_eq!(b.leg_lex, Some(8));
        let single = by(1);
        assert_eq!(single.leg_vec, Some(1));
        assert_eq!(single.leg_lex, None);
        // rrf alone would rank the worse (both-legs rank-8) hit higher:
        assert!(
            b.rrf > single.rrf,
            "rrf must expose the flaw: both-legs rank-8 ({}) > vector-rank-1 ({})",
            b.rrf,
            single.rrf
        );
        // ...but the legs field tells the truth.
        assert_eq!(
            single.leg_lex, None,
            "vector-only hit must report null lexical leg"
        );
        assert_eq!(b.leg_lex, Some(8));
        assert_eq!(b.leg_vec, Some(1));
        let _ = both_legs;
    }

    /// 10 chunks from 2 files, k=10, per-file 3 → 10 results, ≤3 per file.
    #[test]
    fn per_file_cap_backfills() {
        let fused: Vec<FusedHit> = (0..10)
            .map(|i| FusedHit {
                id: i,
                rrf: 1.0 / (60.0 + i as f32),
                leg_vec: Some(i as usize + 1),
                leg_lex: None,
            })
            .collect();
        // ids 0-4 in fileA, 5-9 in fileB.
        let path_of = |id: i64| {
            Some(if id < 5 {
                "a.rs".to_string()
            } else {
                "b.rs".to_string()
            })
        };
        let (out, suppressed) = per_file_cap(&fused, path_of, 3);
        // Spec arithmetic check: with only 2 files and cap 3, "10 results"
        // and "no more than 3 per file" cannot BOTH hold — backfill (the
        // no-recall-loss clause) wins, so the cap is advisory when the
        // corpus cannot fill k from distinct files. With 2 files x cap 3 =
        // 6 rows available, backfill restores the remaining 4.
        assert_eq!(out.len(), 10, "backfill must restore the full k");
        let mut counts = std::collections::HashMap::new();
        for h in &out {
            *counts.entry(path_of(h.id).unwrap()).or_insert(0usize) += 1;
        }
        // 5 per file: the cap kept 3 of each first, then backfilled the rest.
        assert_eq!(
            counts["a.rs"], 5,
            "cap + backfill on a 2-file corpus: {counts:?}"
        );
        assert_eq!(counts["b.rs"], 5);
        assert_eq!(
            suppressed, 4,
            "10 rows, 2 files: 5 per file minus cap 3 → 4 pushed to overflow"
        );
        // Backfill order: kept rows first (rank order), then overflow (rank order).
        let ids: Vec<i64> = out.iter().map(|h| h.id).collect();
        assert_eq!(
            ids,
            vec![0, 1, 2, 5, 6, 7, 3, 4, 8, 9],
            "cap keeps first-3 per file in rank order, overflow backfilled after"
        );
    }

    /// per-file 0 disables the cap entirely — today's ordering, byte for byte.
    #[test]
    fn per_file_zero_disables_cap() {
        let fused: Vec<FusedHit> = (0..10)
            .map(|i| FusedHit {
                id: i,
                rrf: 1.0 / (60.0 + i as f32),
                leg_vec: None,
                leg_lex: Some(i as usize + 1),
            })
            .collect();
        let path_of = |_id: i64| Some("same.rs".to_string());
        let (out, suppressed) = per_file_cap(&fused, path_of, 0);
        assert_eq!(suppressed, 0);
        let ids: Vec<i64> = out.iter().map(|h| h.id).collect();
        let want: Vec<i64> = (0..10).collect();
        assert_eq!(ids, want, "cap 0 must be identity");
    }

    /// BUG 1 regression, in two halves.
    ///
    /// Half (a) — fusion: with `vec_w == 0` and an empty vector leg, the
    /// lexical hits must still rank normally. This is the contract the
    /// optimization relies on: skipping the vector work must not change what
    /// the lexical-only answer looks like.
    #[test]
    fn rrf_zero_vector_weight_ranks_lexical_only() {
        let lex = vec![(7i64, 9.5f32), (3, 5.0), (11, 1.0)];
        let fused = rrf_weighted(&[], &lex, 10, 0.0, 1.0);
        let ids: Vec<i64> = fused.iter().map(|h| h.id).collect();
        assert_eq!(ids, vec![7, 3, 11], "lexical rank order must survive");
        for h in &fused {
            assert!(h.leg_vec.is_none(), "no vector leg may be claimed: {h:?}");
            assert!(h.leg_lex.is_some(), "the lexical leg must be reported");
        }
        // Same call with a non-zero vector weight but no vector hits must not
        // invent one either (an empty leg contributes nothing).
        let fused = rrf_weighted(&[], &lex, 10, 1.0, 1.0);
        assert_eq!(fused.len(), 3);
        assert!(fused.iter().all(|h| h.leg_vec.is_none()));
        // And a zero LEXICAL weight with no lexical hits is the symmetric case.
        let fused = rrf_weighted(&[(1i64, 0.9)], &[], 10, 1.0, 0.0);
        assert_eq!(fused.len(), 1);
        assert!(fused[0].leg_lex.is_none());
    }

    /// Half (b) — the observable the wrapper actually relies on: a lexical
    /// search runs against `Store::open_existing` (the backend-free read path)
    /// and returns real hits, with no embedder constructed and no model file
    /// present. `build_embedder` is not injectable, so this pins the path that
    /// must work without it rather than spying on the call.
    #[test]
    fn lexical_leg_runs_without_a_backend() {
        let root = std::env::temp_dir().join("egr-test-lexonly");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // Build a small index through the normal writer.
        {
            let mut st = crate::store::Store::open(&root, "stub-8", 8).unwrap();
            let rows: Vec<crate::store::ChunkRow> = [
                "the execution provider is selected here",
                "unrelated text about nostalgia",
            ]
            .iter()
            .enumerate()
            .map(|(i, b)| crate::store::ChunkRow {
                path: "doc.txt".into(),
                start_line: i as u32 + 1,
                end_line: i as u32 + 1,
                hash: format!("h{i}"),
                body: (*b).to_string(),
            })
            .collect();
            st.replace_file(
                "doc.txt",
                10,
                1,
                "fh",
                &crate::ceremony::document_digest(crate::ceremony::Kind::Stub),
                &rows,
            )
            .unwrap();
            // The wrapper's consistency check needs a matching vector file.
            write_vectors(&st.vec_path, 8, &vec![vec![0.0f32; 8]; 2], &[1, 2], "t").unwrap();
        }
        // The backend-free open path, exactly as cmd_search uses it when
        // --vector-weight 0.
        let st = crate::store::Store::open_existing(&root).unwrap().unwrap();
        let hits = lexical_hits(
            &st.db,
            &crate::store::fts_query("execution provider"),
            None,
            10,
        )
        .unwrap();
        assert_eq!(hits.len(), 1, "one chunk matches both tokens: {hits:?}");
        assert!(hits[0].1 > 0.0, "bm25 must be a real, positive score");
        let fused = rrf_weighted(&[], &hits, 10, 0.0, 1.0);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].leg_vec, None);
        // The `--path` scope compares against the path AS STORED. These rows
        // were written as the relative "doc.txt" while `cmd_search` canonicalizes
        // --path to an absolute path, so the absolute scope matches nothing and
        // the exact stored path matches. (The real indexer stores absolute
        // display paths, so this only pins the comparison contract.)
        let doc_abs = root.join("doc.txt");
        let abs_scope = lexical_hits(
            &st.db,
            &crate::store::fts_query("execution"),
            Some(doc_abs.to_str().unwrap()),
            10,
        )
        .unwrap();
        assert!(
            abs_scope.is_empty(),
            "scope is compared as stored, not resolved: {abs_scope:?}"
        );
        let outside = lexical_hits(
            &st.db,
            &crate::store::fts_query("execution"),
            Some("other.txt"),
            10,
        )
        .unwrap();
        assert!(outside.is_empty(), "out-of-scope must match nothing");
        let exact = lexical_hits(
            &st.db,
            &crate::store::fts_query("execution"),
            Some("doc.txt"),
            10,
        )
        .unwrap();
        assert_eq!(
            exact.len(),
            1,
            "an exact stored-path scope must keep its row"
        );
    }

    /// Lexical hit: snippet centres on the query term, ≤160 chars, synthetic=false.
    #[test]
    fn snippet_centres_on_lexical_term() {
        // Term at offset ~500.
        let mut body = String::from("start ");
        while body.len() < 500 {
            body.push_str("filler ");
        }
        body.push_str("execution provider lives here");
        let s = lexical_snippet(&body, 41, &["provider".to_string()]);
        assert!(
            !s.synthetic,
            "term-centred snippet is a locator, not a preview"
        );
        assert!(s.text.contains("provider"), "snippet: {:?}", s.text);
        assert!(
            s.text.chars().count() <= 160,
            "len: {}",
            s.text.chars().count()
        );
        // The matched line is within the chunk; here everything is one line.
        assert_eq!(s.line, 41);
    }

    /// Vector-only hit: no query term present → first non-blank line,
    /// synthetic=true, hard cap 160.
    #[test]
    fn snippet_vector_only_is_marked_synthetic() {
        let body = "\n\n   \nlet semantic = match_here(); // first non-blank\nmore";
        let s = preview_snippet(body, 10);
        assert!(s.synthetic);
        assert_eq!(s.text, "let semantic = match_here(); // first non-blank");
        assert_eq!(s.line, 10);
        // Long line is hard-capped at 160 chars with ellipsis.
        let long = "x".repeat(300);
        let s2 = preview_snippet(&long, 1);
        assert_eq!(s2.text.chars().count(), 161); // 160 + '…'
        assert!(s2.text.ends_with('…'));
        // Lexical path with stemmed-away token also degrades to synthetic.
        let s3 = lexical_snippet("nothing here matches", 7, &["zzz".to_string()]);
        assert!(s3.synthetic);
    }

    /// match.line must be ABSOLUTE in the file, not an offset in the chunk.
    #[test]
    fn snippet_line_is_absolute() {
        // Chunk starts at line 41; the term sits on its 3rd line.
        let body = "line one\nline two\nneedle here\nline four";
        let s = lexical_snippet(body, 41, &["needle".to_string()]);
        assert_eq!(s.line, 43, "41 + offset 2 = 43");
        assert!(s.text.contains("needle"));
        assert!(!s.synthetic);
    }
}
