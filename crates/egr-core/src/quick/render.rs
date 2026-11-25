//! Output rendering for `egr quick`: same result-shape contract as `search`
//! (`query`, `k`, `files`, `suppressed_same_file`, `results[]` with
//! `rank`/`path`/`line`/`line_end`/`legs`/`cosine`/`bm25`/`rrf`, plus
//! `match` at `--detail snippet` / `body` at `--detail full`), so existing
//! consumers parse both. Additions: top-level `mode`, `judge` and
//! `est_seconds`, per-hit `cosine_source` naming the model behind `cosine`, and
//! per-hit `legs.lexical_state` / `bm25_state` (`"ran"` | `"skipped"` |
//! `"empty_query"`) saying whether the lexical leg actually looked — the
//! `legs.lexical` / `bm25` `null`s are ambiguous without them.
//!
//! `line`/`line_end` are REAL source line numbers from the chunker (the
//! chunks carry them); `match` is only a term locator (`synthetic:false`)
//! when the lexical leg actually located the hit's chunk — every rerank- or
//! static-scored hit reports a preview (`synthetic: true`). A slice cannot
//! locate a token at line granularity, so its precision is never claimed.

use crate::commands::Detail;
use crate::commands::json_str;
use crate::search::{MatchSnippet, lexical_snippet, occurrence_snippet};
use crate::store::fts_tokens;

use super::Outcome;

/// `match` for one hit at `--detail snippet`.
///
/// Two different claims are available, and they are NOT interchangeable:
///
/// - `locator: "term"` ONLY when the lexical leg itself supported the hit's
///   chunk. There the token occurrence is part of why the hit ranked.
/// - `locator: "occurrence"` for an already-ranked (rerank/static) hit where a
///   query token genuinely occurs in the chunk BODY. This is new: the previous
///   version could not offer it, because the token scan ran over
///   `slice_words()`, which joins on ' ' and therefore has NO newlines — the
///   old line math was structurally guaranteed to yield the chunk-start line
///   (measured: a line-21 target reported `match.line:1, synthetic:false`,
///   sending agents to the wrong end of the file).
///
/// The slice was the problem, not the body. `QuickHit::body` is the real text
/// with its real newlines, so scanning IT yields a genuine line. The claim is
/// still labelled `occurrence`, never `term`: the judge scored slice
/// SEMANTICS, so this line is not why the hit ranked — only that the token
/// occurs there. Inside a ≤120-line chunk a token can sit in an unrelated
/// corner (a decoy on the same line number as the answer), and the distinct
/// label is what makes that safe to publish. `occurrence_snippet` carries the
/// full note.
///
/// Degrades to `preview` when no token occurs (a paraphrase, zero shared
/// tokens), so a hit is never worse than it was before this existed.
pub(crate) fn snippet_for(hit: &super::QuickHit, query: &str) -> MatchSnippet {
    let tokens = fts_tokens(query);
    if hit.leg_lex.is_some() {
        // A lexical hit located at chunk granularity is a true term locator.
        lexical_snippet(&hit.body, hit.line, &tokens)
    } else {
        // Already ranked by semantics: name the line if a token really occurs
        // in the body (`occurrence`), else fall back to the same preview the
        // pre-0.9 renderer emitted.
        occurrence_snippet(&hit.body, hit.line, &tokens)
    }
}

pub(crate) fn render_json(out: &Outcome, query: &str, k: usize, detail: Detail) -> String {
    let mut s = String::from("{\"query\":");
    s.push_str(&json_str(query));
    s.push_str(&format!(",\"k\":{k}"));
    s.push_str(&format!(",\"mode\":\"{}\"", out.mode));
    // WHICH model ordered the results, by artifact identity. Alongside
    // `cosine_source` this is the pair that keeps a run auditable: `mode` says
    // a rerank ran, `judge` says what ran it.
    // `locator` sits beside `judge` for the same reason: it names what moved the
    // order. Absent (null) when `--locator off`, so a reader can tell a plain
    // rerank from a locator-assisted one without guessing.
    match out.locator {
        Some(l) => s.push_str(&format!(",\"locator\":\"{l}\"")),
        None => s.push_str(",\"locator\":null"),
    }
    match &out.judge {
        Some(j) => s.push_str(&format!(",\"judge\":{}", json_str(j))),
        None => s.push_str(",\"judge\":null"),
    }
    s.push_str(&format!(",\"est_seconds\":{:.2}", out.est_seconds));
    s.push_str(&format!(",\"files\":{}", out.files));
    s.push_str(&format!(
        ",\"suppressed_same_file\":{}",
        out.suppressed_same_file
    ));
    s.push_str(&format!(
        ",\"skipped\":{{\"binary\":{},\"too_big\":{},\"non_utf8\":{},\"failed\":{}}}",
        out.stats.binary, out.stats.too_big, out.stats.non_utf8, out.stats.failed
    ));
    s.push_str(",\"results\":[");
    for (rank, hit) in out.results.iter().enumerate() {
        if rank > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"rank\":{},\"path\":{},\"line\":{},\"line_end\":{}",
            rank + 1,
            json_str(&hit.path),
            hit.line,
            hit.line_end
        ));
        // `legs.lexical` is `null` in three different situations (the leg was
        // never built, the query had no FTS tokens, or it ran and missed).
        // `lexical_state` is the discriminator and is always present, so a
        // reader never has to infer "the leg did not look" from a `null` that
        // also means "it looked and found nothing".
        let ls = out.lexical_state.as_str();
        match (hit.leg_vec, hit.leg_lex) {
            (Some(v), Some(l)) => s.push_str(&format!(
                ",\"legs\":{{\"vector\":{},\"lexical\":{},\"lexical_state\":\"{ls}\"}}",
                v, l
            )),
            (Some(v), None) => s.push_str(&format!(
                ",\"legs\":{{\"vector\":{},\"lexical\":null,\"lexical_state\":\"{ls}\"}}",
                v
            )),
            (None, Some(l)) => s.push_str(&format!(
                ",\"legs\":{{\"vector\":null,\"lexical\":{},\"lexical_state\":\"{ls}\"}}",
                l
            )),
            (None, None) => s.push_str(&format!(
                ",\"legs\":{{\"vector\":null,\"lexical\":null,\"lexical_state\":\"{ls}\"}}"
            )),
        }
        match hit.cosine {
            Some(c) => s.push_str(&format!(",\"cosine\":{:.4}", c)),
            None => s.push_str(",\"cosine\":null"),
        }
        // Always present: names the model behind `cosine` ("rerank" (hs1
        // logit) | "rerank_cosine" (embedder cosine) | "static" (potion)) so a
        // model swap between modes cannot read as a relevance delta.
        s.push_str(&format!(",\"cosine_source\":\"{}\"", hit.cosine_source));
        match hit.bm25 {
            Some(b) => s.push_str(&format!(",\"bm25\":{:.4}", b)),
            None => s.push_str(",\"bm25\":null"),
        }
        // Same three-way discriminator as `legs.lexical_state`: a `bm25: null`
        // alone cannot distinguish "the leg never ran" from "it ran and
        // missed". Emitted on every hit so the pair is always readable.
        s.push_str(&format!(
            ",\"bm25_state\":\"{}\"",
            out.lexical_state.as_str()
        ));
        s.push_str(&format!(",\"rrf\":{:.6}", hit.rrf));
        match detail {
            Detail::Snippet => {
                let m = snippet_for(hit, query);
                // `quote` carries the same additive contract as `search`: the
                // verbatim source line (or null when the snippet is a preview
                // and has no honest line to point at). quick reads its own
                // chunk bodies from disk, so it quotes exactly like search.
                let q = match &m.quote {
                    Some(s) => json_str(s),
                    None => "null".to_string(),
                };
                s.push_str(&format!(
                    ",\"match\":{{\"line\":{},\"text\":{},\"synthetic\":{},\"locator\":\"{}\",\"quote\":{},\"quote_truncated\":{}}}",
                    m.line,
                    json_str(&m.text),
                    m.synthetic(),
                    m.locator.as_str(),
                    q,
                    m.quote_truncated
                ));
            }
            Detail::Full => {
                s.push_str(",\"body\":");
                s.push_str(&json_str(&hit.body));
            }
            Detail::Paths => {}
        }
        s.push('}');
    }
    s.push(']');
    // Same `timings_ms` convention as `search`: always present, integer
    // milliseconds, a zero means the stage did not run. `--fast` therefore
    // reports rerank=0 embedder_load=0; `judge`=null names the same fact
    // without inference. `judge_load` is the judge's OWN load cost, kept
    // distinct from `embedder_load` so a cross-encoder load is never read as
    // an index-embedder load — machine-checkable, like every
    // other elided stage in this codebase.
    s.push_str(&format!(
        ",\"timings_ms\":{{\"walk\":{},\"static\":{},\"fts\":{},\"rerank\":{},\"judge_load\":{},\"embedder_load\":{},\"session_load\":{},\"tokenizer_load\":{},\"daemon\":{},\"judge\":{},\"via_daemon\":{},\"locator\":{},\"judge_pairs\":{},\"total\":{}}}",
        out.timings.walk,
        out.timings.static_ms,
        out.timings.fts,
        out.timings.rerank,
        out.timings.judge_load,
        out.timings.embedder_load,
        out.timings.session_load,
        out.timings.tokenizer_load,
        out.timings.daemon,
        out.timings.judge,
        out.timings.via_daemon,
        out.timings.locator,
        out.timings.judge_pairs,
        out.timings.total
    ));
    s.push('}');
    s
}

pub(crate) fn render_human(out: &Outcome, query: &str, detail: Detail) {
    if out.results.is_empty() {
        println!("no results");
        return;
    }
    for (rank, hit) in out.results.iter().enumerate() {
        println!(
            "{:>2}. {}:{}-{} (score {:>8.4})",
            rank + 1,
            hit.path,
            hit.line,
            hit.line_end,
            hit.cosine.unwrap_or(0.0)
        );
        match detail {
            Detail::Full => {
                for line in hit.body.lines().take(12) {
                    println!("    | {line}");
                }
            }
            Detail::Snippet => {
                let m = snippet_for(hit, query);
                let tag = if m.synthetic() { "~" } else { ">" };
                println!("    {tag} {}: {}", m.line, m.text);
            }
            Detail::Paths => {}
        }
    }
}
