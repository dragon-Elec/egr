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

/// Cap on the deduped union of static ∪ BM25 candidates (the default; the
/// live value comes from `--union-cap` / `EGR_UNION_CAP` via [`Overrides`]).
pub(crate) const UNION_CAP: usize = 28;

/// Query-shape default depths/quotas (measured; see `plan_with`). Kept as
/// named constants so the override path and the route path cannot drift.
const DEPTH_IDENT: usize = 15;
const DEPTH_NL: usize = 25;
const QUOTA_IDENT: usize = 10;
const QUOTA_NL: usize = 0;

pub(crate) struct Plan {
    /// How many static (potion) hits feed the union.
    pub static_depth: usize,
    /// How many BM25 hits feed the union. 0 disables the FTS build+query
    /// (the in-memory index costs ~2 MB at 1k chunks, worth skipping for
    /// pure-semantic queries where its hits were measured as noise).
    pub bm25_quota: usize,
    /// Cap on the deduped union of the two legs (`--union-cap`).
    pub union_cap: usize,
    /// Whether the f2llm rerank over slices runs at all (`--fast` skips it).
    pub rerank: bool,
}

/// Explicit overrides for the routing defaults, from `--static-depth`,
/// `--bm25-quota` and `--union-cap`. `None` = use the query-shape default
/// (i.e. `auto`). An explicit value overrides the router for BOTH query
/// shapes — that is the point of exposing the knob.
#[derive(Default, Debug)]
pub(crate) struct Overrides {
    pub static_depth: Option<usize>,
    pub bm25_quota: Option<usize>,
    pub union_cap: Option<usize>,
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

/// The router, plus explicit `--static-depth` / `--bm25-quota` / `--union-cap`
/// overrides that win over the shape test for BOTH query shapes. With
/// `Overrides::default()` this is byte-identical to the pre-flag behaviour
/// (the default-identity contract).
pub(crate) fn plan_with(query: &str, fast: bool, ov: &Overrides) -> Plan {
    let ident = identifierish(query);
    Plan {
        // 15/25 are the measured depths for the two query shapes (from the
        // design measurements: identifier leg found its answer inside 15 in
        // every identifier case, paraphrase queries needed 25).
        static_depth: ov
            .static_depth
            .unwrap_or(if ident { DEPTH_IDENT } else { DEPTH_NL }),
        bm25_quota: ov
            .bm25_quota
            .unwrap_or(if ident { QUOTA_IDENT } else { QUOTA_NL }),
        union_cap: ov.union_cap.unwrap_or(UNION_CAP),
        rerank: !fast,
    }
}

/// Project the run's seconds from chunk count, BEFORE any embedding (the
/// budget gate). The static leg measured 880 chunks/s; the f2llm rerank of a
/// capped candidate slice set measured 1.5–2.6 s depending on payload
/// (the cap is `--union-cap`, default `UNION_CAP`, so this is effectively
/// constant plus a small per-slice term).
///
/// Projection is a REFUSAL gate, not a promise: it exists so an oversize
/// tree fails in ~0.1 s with three actionable hints instead of burning
/// minutes. The `est_seconds` output field carries this same number so a
/// caller can see what the gate believed.
pub(crate) fn projected_seconds(chunks: f64, rerank: bool, union_cap: usize) -> f64 {
    let static_s = chunks / 880.0;
    // Rerank: fixed ~1.5 s (one batch of ≤union_cap slices ≈ 150 tokens each)
    // plus a small per-slice term; measured 1.5–2.6 s over the measured range
    // (default cap 28). The `union_cap` term keeps the gate honest when the
    // cap is raised — a larger candidate set means more slices to embed.
    let rerank_s = if rerank {
        1.5 + 0.02 * chunks.min(union_cap as f64)
    } else {
        0.0
    };
    // walk+chunk measured 0.01 s at 2 MB; ~10 MB/s is the honest floor.
    let walk_s = chunks * 8.0 / 700_000.0;
    static_s + rerank_s + walk_s
}
