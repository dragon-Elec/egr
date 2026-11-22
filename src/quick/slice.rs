//! The rerank unit and the vector helpers it needs: `slice_words` (what text
//! the judge is handed per candidate) plus `dot`/`normalize`.
//!
//! Split out of `mod.rs` when that file reached the 35 KB cap. This is the
//! module the slice work lives in — a change to how a candidate is presented
//! to the judge belongs here, not in the orchestration in `mod.rs`.

use anyhow::Result;

pub(super) fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
    anyhow::ensure!(
        a.len() == b.len(),
        "vector width mismatch {} != {}",
        a.len(),
        b.len()
    );
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

/// Unit-normalize in place; the graph already L2-normalizes, this is the
/// belt-and-braces that keeps a NaN/zero query from poisoning every cosine.
pub(super) fn normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

/// `slice_words(body, n)` — the rerank unit. `n == 0` means the whole chunk
/// (no slicing): the candidate text handed to the embedder is then the full
/// chunk body. A positive `n` keeps the first `n` whitespace-separated words.
///
/// NOTE: this string REACHES THE EMBEDDER (rerank slices are embedded), so
/// `--rerank-slice-words` is an input-shape knob in the same class as
/// `--chunk-max-chars`. It is deliberately NOT in `ceremony::document_digest`
/// because `quick` is a no-index, read-only path: the slice feeds a transient
/// in-memory `embed_batch` and is never persisted, so there is no cache key
/// for a change to miss (the daemon holds no per-text cache across requests —
/// `daemon/mod.rs`). The digest exists to invalidate the `index` side, where a
/// change to embedded text MUST re-embed; if a future change ever persists a
/// rerank slice, this knob must move into `document_digest`.
pub(crate) fn slice_words(body: &str, words: usize) -> String {
    if words == 0 {
        return body.to_string();
    }
    body.split_whitespace()
        .take(words)
        .collect::<Vec<&str>>()
        .join(" ")
}
