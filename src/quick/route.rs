//! Query-shape routing for `egr quick`: deterministic, ~30 lines, no model
//! call. Identifier-ish queries (path separators, `::`, snake_case,
//! camelCase, SCREAMING_CASE, error-code patterns) get a shallower static
//! candidate pool WITH the BM25 leg; natural-language queries get a deeper
//! static pool and let the semantic side lead.
//!
//! Why the direction of the default matters (measured, from the design of
//! `quick`): equal-weight RRF of static+BM25 measured **4× worse** than
//! static alone on paraphrase queries because BM25 scores zero there and
//! dilutes. So the union is per-leg quotas, and the identifier direction is
//! nearly harmless when wrong (a natural query misrouted to depth 15 + BM25
//! still finds its answer; the reverse direction pays the 4× dilution).

/// Cap on the deduped union of static ∪ BM25 candidates.
pub(crate) const UNION_CAP: usize = 28;

pub(crate) struct Plan {
    /// How many static (potion) hits feed the union.
    pub static_depth: usize,
    /// How many BM25 hits feed the union. 0 disables the FTS build+query
    /// (the in-memory index costs ~2 MB at 1k chunks, worth skipping for
    /// pure-semantic queries where its hits were measured as noise).
    pub bm25_quota: usize,
    /// Whether the f2llm rerank over slices runs at all (`--fast` skips it).
    pub rerank: bool,
}

/// Deterministic query-shape test: identifier-ish or error-code-shaped.
pub(crate) fn identifierish(q: &str) -> bool {
    let t = q.trim();
    if t.is_empty() {
        return false;
    }
    // error-code-ish: EACCES, ENOENT, HTTP_502, SIGKILL — word chars with a
    // mix of case and separators, or digits inside a word.
    let has_sep = t.contains('/') || t.contains("::") || t.contains('_') || t.contains('.');
    let chars: Vec<char> = t.chars().filter(|c| c.is_alphanumeric()).collect();
    if chars.is_empty() {
        return has_sep; // e.g. "a::b" — separators alone still smell like a path
    }
    let has_upper = chars.iter().any(|c| c.is_uppercase());
    let has_lower = chars.iter().any(|c| c.is_lowercase());
    let mixed_case = has_upper && has_lower;
    let screaming = chars.iter().all(|c| !c.is_lowercase());
    // camelCase: an uppercase letter at a non-word-start position.
    let camel = t.char_indices().any(|(i, c)| {
        c.is_uppercase()
            && i > 0
            && t[..i]
                .chars()
                .last()
                .is_some_and(|p| p.is_lowercase() || p.is_numeric())
    });
    let digit_in_word = t.chars().any(|c| c.is_numeric()) && t.split_whitespace().count() <= 2;
    has_sep || camel || mixed_case || (screaming && t.len() <= 40) || digit_in_word
}

pub(crate) fn plan(query: &str, fast: bool) -> Plan {
    let ident = identifierish(query);
    Plan {
        // 15/25 are the measured depths for the two query shapes (from the
        // design measurements: identifier leg found its answer inside 15 in
        // every identifier case, paraphrase queries needed 25).
        static_depth: if ident { 15 } else { 25 },
        bm25_quota: if ident { 10 } else { 0 },
        rerank: !fast,
    }
}

/// Project the run's seconds from chunk count, BEFORE any embedding (the
/// budget gate). The static leg measured 880 chunks/s; the f2llm rerank of a
/// capped ~28-candidate slice set measured 1.5–2.6 s depending on payload
/// (the cap is fixed by UNION_CAP, so this is effectively constant plus a
/// small per-slice term).
///
/// Projection is a REFUSAL gate, not a promise: it exists so an oversize
/// tree fails in ~0.1 s with three actionable hints instead of burning
/// minutes. The `est_seconds` output field carries this same number so a
/// caller can see what the gate believed.
pub(crate) fn projected_seconds(chunks: f64, rerank: bool) -> f64 {
    let static_s = chunks / 880.0;
    // Rerank: fixed ~1.5 s (one batch of ≤28 slices ≈ 150 tokens each) plus a
    // small per-slice term; measured 1.5–2.6 s over the measured range.
    let rerank_s = if rerank {
        1.5 + 0.02 * chunks.min(28.0)
    } else {
        0.0
    };
    // walk+chunk measured 0.01 s at 2 MB; ~10 MB/s is the honest floor.
    let walk_s = chunks * 8.0 / 700_000.0;
    static_s + rerank_s + walk_s
}
