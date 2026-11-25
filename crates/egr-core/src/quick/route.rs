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

/// NL depth on a corpus LARGE ENOUGH that the widened static draw is not
/// drawing from a corpus barely larger than the union it fills (see
/// [`nl_deep_enough`]), and the union cap that goes WITH it.
const DEPTH_NL_LARGE: usize = 40;
/// The widened route raises the cap too, because the measured D40 arm ran
/// `--static-depth 40 --union-cap 40`. At the shipped cap of 28 the union
/// truncation would cut answers sitting at static ranks 29-33 in the widened
/// band -- silently losing several of the nine recoveries. Reproducing the
/// measured configuration means reproducing the cap: see `bench/depth-gate/`.
const UNION_CAP_NL_LARGE: usize = 40;

/// Chunk count at and above which an NL query routes to the deep configuration.
///
/// `2 * cap`, where `cap` is the union cap the deep route will ACTUALLY use —
/// [`UNION_CAP_NL_LARGE`] (40) unless `--union-cap` says otherwise, so the
/// shipped threshold is 80. The invariant belongs to the measured arm, not to
/// the shallow cap: at depth 40 the static leg can fill the whole union by
/// itself, and a corpus barely larger than that union is where the widened
/// draw was measured to rank WORSE.
///
/// **Measured (`bench/depth-gate/`):** explicit `--static-depth 40
/// --union-cap 40` on CoREB gave found@10 **112/120 vs 103**, McNemar
/// **+9/-0, p = 0.0039**, every recovery from the E0-named misses, zero churn.
/// The SAME flags on the probe (~50 chunks) gave **44/48 vs 45**: `deploy.sh`
/// and `bundle.min.js` fell out. Depth right, unconditional application wrong --
/// this threshold is the conditional that keeps both.
///
/// What that probe loss is NOT: BM25 displacement. The NL route sets
/// `bm25_quota = 0` ([`QUOTA_NL`]), so the leg a "leaves the other leg room"
/// story protects is not running at all, and the banked A2 arm agrees --
/// `--bm25-quota 10` on the shipped route measured CoREB **112 vs 112**. The
/// real justification is the probe's **44 vs 45**: at ~50 chunks the widened
/// static draw is ranking the corpus worse than the narrow one, and the
/// conditional keeps the widener on corpora where it was measured to help.
pub(crate) fn nl_deep_enough(n_chunks: usize, union_cap: usize) -> bool {
    n_chunks >= 2 * union_cap
}

/// Word count above which a query is natural language regardless of the tokens
/// it contains. Six covers `access_token refresh_token` (2), `rss_mb latency_ms`
/// (2) and `docker push registry.example.com` (3) with room to spare, while a
/// question is a sentence. See [`identifierish`] for why length, not token
/// content, is the property that separates the two shapes.
const MAX_IDENT_WORDS: usize = 6;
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
///
/// **A query longer than [`MAX_IDENT_WORDS`] is natural language, full stop.**
/// That gate is a bug fix, not a refinement (2026-11-20). The previous
/// predicate judged case and separators over the WHOLE query, so
/// `mixed_case = has_upper && has_lower` was true for any capitalised English
/// sentence, and `'.'` counted as a path separator for any sentence ending in
/// a period. Measured before the fix: **CoREB's 120 natural-language queries
/// routed identifier-ish 120/120, NL 0/120** — the NL leg was unreachable for
/// exactly the queries it exists for, and a real user typing "Where is the
/// config file?" got the identifier leg. Confirmed against the binary:
/// unflagged CoREB output matched `--static-depth 15 --bm25-quota 10` on 5/5
/// queries and differed from `25/0` on 4/5.
///
/// Scoping the token tests to words was tried first and was **not enough**:
/// CoREB sentences legitimately CONTAIN identifier tokens (`hubs_count`,
/// `S_i`, `scores[i]`), so a per-word test still routed 115/120 as identifier.
/// Length is the property that actually separates the two shapes — a search
/// for a symbol is short, a question is a sentence.
///
/// After the fix: CoREB 120/120 route NL, and the probe routes 13 of its 50
/// queries identifier-ish. Read that 13 carefully — it is NOT the set a reader
/// would assume. Before the word gate the same predicate accepted **18**
/// (`Matryoshka leading coordinates`, `180 C 35 minutes`, `Out of memory:
/// Killed process`, `Failed password for invalid user`, `Call Trace` all left
/// with it), so the count fell 18 -> 13, and the 13 that remain include
/// `EGR2 calibration scales`, which is held ONLY by the all-caps branch of
/// `interior_cap` (documented there; it is load-bearing).
///
/// The interior-dot rule above (2026-11-23) is **probe-NEUTRAL**: re-running
/// `identifierish` over all 50 queries gives the same 13 with the same
/// membership as `t.contains('.')` did, because every dot in the probe is
/// already between names (`registry.example.com`, `html.parser`). Its work is
/// on the sentences the probe does not contain — `Where is the config file.`.
///
/// The controls
/// (`getUserById`, `src/commands/quick.rs`, `HTTP_502`, `EGR_NO_DAEMON`,
/// `EACCES`, `SIGKILL`, `max_chars`, `access_token refresh_token`, `docker
/// push registry.example.com`, `HashMap total_cmp`, `rss_mb latency_ms`) all
/// stay identifier-ish while `Where is the config file?` and
/// `how does the chunker split words` route NL.
///
/// A `.` counts as a separator only when it is INTERIOR to a token — see
/// `interior_dot` for the rule and for why "alphanumeric on both sides"
/// alone was not enough.
pub(crate) fn identifierish(q: &str) -> bool {
    let t = q.trim();
    if t.is_empty() {
        return false;
    }
    let words: Vec<&str> = t.split_whitespace().collect();
    // THE SHAPE GATE. A sentence is NL however many identifiers it mentions.
    if words.len() > MAX_IDENT_WORDS {
        return false;
    }
    let has_sep = t.contains('/') || t.contains("::") || t.contains('_') || interior_dot(t);
    let chars: Vec<char> = t.chars().filter(|c| c.is_alphanumeric()).collect();
    if chars.is_empty() {
        return has_sep; // e.g. "a::b" — separators alone still smell like a path
    }
    let has_upper = chars.iter().any(|c| c.is_uppercase());
    let has_lower = chars.iter().any(|c| c.is_lowercase());
    // `interior_cap` is true for a capital INSIDE a word (`getUserById`,
    // `maxUnavailable`) and for an ALL-CAPS token (`EGR2`, `HTTP`, `TLS`) —
    // an acronym's capitals are interior to the word too, so the acronym case
    // is this branch, not "mixed case" (the old comment filed it there, and
    // claimed "a leading capital only" was never identifier case, which its
    // own one-word clause contradicts: `Configuration` alone does route
    // identifier, because a SINGLE capitalised word is a symbol while a
    // capitalised SENTENCE is not — the word-count gate separates them).
    //
    // The acronym branch is LOAD-BEARING, measured 2026-11-23. An acronym is a
    // lexical token, and only the identifier route carries the BM25 quota
    // (`QUOTA_IDENT` vs `QUOTA_NL = 0`). `EGR2 calibration scales` (probe idx
    // 30 -> `store.rs`) is the one probe query this clause decides, at k=25 on
    // `probe/corpus`:
    //
    //   static-depth | bm25-quota | store.rs
    //   15           | 10         | rank 1
    //   25           | 0          | ABSENT
    //   25           | 10         | rank 1
    //   40           | 0          | ABSENT
    //   40           | 10         | ABSENT
    //
    // Routing it NL picks the 25/0 row and turns a rank-1 answer into a miss.
    // So: correct the DOC, never the predicate. Do not delete this clause, do
    // not narrow it, do not make acronyms route NL without a new gate.
    let interior_cap = words
        .iter()
        .any(|w| w.chars().skip(1).any(|c| c.is_uppercase()));
    let mixed_case = interior_cap || (has_upper && has_lower && words.len() == 1);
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
    // "Any digit anywhere, in a query of one or two words" — NOT "a digit
    // inside a word" (the old name implied a test this never performed). The
    // shapes it is for: `v1`, `sha 3f2a`, `usb 2-3`, `HTTP 502`. The reachable
    // false positives are `part 2`, `step 5`, `version 3` — a two-word phrase
    // with a count in it routes identifier-ish. That direction is the
    // deliberate one (module docs: an identifier misroute is nearly harmless,
    // the reverse costs 4x), so this is a named cost, not a bug.
    let short_with_digit = t.chars().any(|c| c.is_numeric()) && words.len() <= 2;
    // SCREAMING_CASE, bounded so a long all-caps phrase is still a phrase. The
    // bound is 40 CHARS: `t.len()` measured UTF-8 bytes on a `&str`, so the
    // same query got a different verdict depending on its alphabet. 40 itself
    // is UNMEASURED — it bounds the 6-word gate's overreach rather than
    // encoding a measurement, and `all_caps_is_bounded_in_chars_not_bytes`
    // exists to make any change to it deliberate.
    //
    // Reach: this clause only decides when nothing else fires. `interior_cap`
    // holds any token with a second uppercase letter, and `short_with_digit`
    // holds any 1-2 word digit query, so the diverging shape is 3+ words of one
    // multibyte capital followed by digits.
    let screaming_code = screaming && t.chars().count() <= 40;
    has_sep || camel || mixed_case || screaming_code || short_with_digit
}

/// Does a `.` separate names here, or end a sentence?
///
/// A `.` is a path/namespace separator only when it is INTERIOR to a token: a
/// name-like segment before it (two or more alphanumerics) and at least one
/// alphanumeric after it. That keeps `main.c`, `html.parser`,
/// `registry.example.com` and `192.168.1.1` identifier-ish, and sends the
/// sentence period to NL: `file.` and `step 2. run` have nothing after the
/// dot, and `e.g. this` is the case that forced the length clause — its dot
/// IS alphanumeric-on-both-sides, but an abbreviation is single letters around
/// its dots, so the left segment is one char and it does not count.
///
/// A dot RUN of two or more (`0..10`, a Rust range; `src/..` already carries a
/// `/`) is one separator as a unit. A bare `..` is not: there is no name on
/// either side of it to separate.
///
/// Named cost, measured on the predicate: a LEADING dot does not separate, so
/// `.gitignore` alone now routes NL (it was identifier-ish when any `.`
/// counted). That is the price of "alphanumeric on both sides" and it is the
/// side the module docs choose: an NL misroute keeps both legs' candidates, an
/// identifier misroute of a real sentence costs 4x.
fn interior_dot(t: &str) -> bool {
    t.split_whitespace().any(|tok| {
        let cs: Vec<char> = tok.chars().collect();
        let mut i = 0usize;
        while i < cs.len() {
            if cs[i] != '.' {
                i += 1;
                continue;
            }
            let start = i;
            while i < cs.len() && cs[i] == '.' {
                i += 1;
            }
            let run = i - start;
            let has_after = cs.get(i).is_some_and(|c| c.is_alphanumeric());
            let left = cs[..start]
                .iter()
                .rev()
                .take_while(|c| c.is_alphanumeric())
                .count();
            // A single dot needs a NAME on its left (>=2) so `e.g.` does not
            // count; a run needs one char, because `0..10` has a digit on each
            // side and that is enough to call it a range.
            let sep = if run == 1 {
                has_after && left >= 2
            } else {
                has_after && left >= 1
            };
            if sep {
                return true;
            }
        }
        false
    })
}

/// The router, plus explicit `--static-depth` / `--bm25-quota` / `--union-cap`
/// overrides that win over the shape test for BOTH query shapes. With
/// `Overrides::default()` this is byte-identical to the pre-flag behaviour
/// (the default-identity contract).
///
/// `n_chunks` is the REAL chunk count from pass 2 (`retain_tree`), not the
/// pass-1 byte projection: the threshold below is a recall decision, so it must
/// use the quantity the static leg actually ranks. Callers that have not
/// chunked yet (the census/budget gate, which needs only the shape-INDEPENDENT
/// knobs) do not call this function.
pub(crate) fn plan_with(query: &str, fast: bool, ov: &Overrides, n_chunks: usize) -> Plan {
    let ident = identifierish(query);
    // Decide `deep` against the cap the deep route WILL use, never the shallow
    // one. `nl_deep_enough`'s invariant is `2 * cap` and the cap a deep route
    // selects is UNION_CAP_NL_LARGE (40), so the shipped threshold is 80.
    // Deciding against UNION_CAP (28) set the threshold at 56 while the route
    // went on to select depth 40 + cap 40, so a 56-79 chunk corpus drew depth
    // 40 into a 40-slot union -- the configuration the probe measured as
    // harmful (44/48 at ~50 chunks) -- and `--union-cap 40` moved the threshold
    // to 80 while keeping depth 40, i.e. the same corpus routed differently
    // depending on whether the user stated the cap. Applying the invariant
    // moves the 56-79 band to depth 25 / cap 28, which is what the probe's
    // 50-chunk measurement supports. An explicit `--union-cap` IS the user's
    // definition of the cap, so it moves the threshold with it.
    let cap_for_threshold = ov.union_cap.unwrap_or(UNION_CAP_NL_LARGE);
    let deep = !ident && nl_deep_enough(n_chunks, cap_for_threshold);
    // The widened route carries its OWN cap (see UNION_CAP_NL_LARGE). An
    // explicit --union-cap still wins, because it is the user's decision.
    let union_cap = ov
        .union_cap
        .unwrap_or(if deep { UNION_CAP_NL_LARGE } else { UNION_CAP });
    Plan {
        // 15/25 are the measured depths for the two query shapes (identifier
        // leg found its answer inside 15 in every identifier case; paraphrase
        // queries needed 25).
        static_depth: ov.static_depth.unwrap_or(if ident {
            DEPTH_IDENT
        } else if deep {
            DEPTH_NL_LARGE
        } else {
            DEPTH_NL
        }),
        bm25_quota: ov
            .bm25_quota
            .unwrap_or(if ident { QUOTA_IDENT } else { QUOTA_NL }),
        union_cap,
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
    // walk+chunk measured 0.01 s for 1,000 chunks (2 MB of 2000-char chunks).
    // The term is per CHUNK, not per byte: `chunks * 8 / 700_000` is ~11 ms at
    // 1,000 chunks, which is that measurement. (The comment here used to read
    // "~10 MB/s", a byte model that works out to `chunks/5000` — 17.5x this
    // term. The code matched its measurement; the prose did not.) Neither
    // constant is pinned by a test: 880.0 is the measured static-leg
    // throughput (module docs), while 700_000.0 has no recorded derivation and
    // is only calibrated by the 11 ms/1k measurement above.
    let walk_s = chunks * 8.0 / 700_000.0;
    static_s + rerank_s + walk_s
}

#[cfg(test)]
mod route_depth_tests;
