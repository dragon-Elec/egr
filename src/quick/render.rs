//! Output rendering for `egr quick`: same result-shape contract as `search`
//! (`query`, `k`, `files`, `suppressed_same_file`, `results[]` with
//! `rank`/`path`/`line`/`line_end`/`legs`/`cosine`/`bm25`/`rrf`, plus
//! `match` at `--detail snippet` / `body` at `--detail full`), so existing
//! consumers parse both. Additions: top-level `mode` and `est_seconds`.
//!
//! `line`/`line_end` are REAL source line numbers from the chunker (the
//! chunks carry them); a slice-based match is described at the slice head
//! and `match.synthetic` is `true` whenever the citation is the chunk head
//! rather than a located term — never overclaim precision.

use crate::commands::json_str;
use crate::commands::Detail;
use crate::search::{lexical_snippet, preview_snippet, MatchSnippet};
use crate::store::fts_tokens;

use super::{slice_words, Outcome, SLICE_WORDS};

/// `match` for one hit at `--detail snippet`: centres on the first query
/// term found in the SLICE when rerank ran (the slice is what was scored),
/// falling back to the whole-chunk preview shape otherwise.
fn snippet_for(hit: &super::QuickHit, query: &str) -> MatchSnippet {
    let tokens = fts_tokens(query);
    if hit.leg_lex.is_some() {
        // A lexical hit located at chunk granularity is a true locator.
        lexical_snippet(&hit.body, hit.line, &tokens)
    } else {
        // Rerank scored the slice; cite the slice head honestly.
        let slice = slice_words(&hit.body, SLICE_WORDS);
        let m = lexical_snippet(&slice, hit.line, &tokens);
        if m.synthetic {
            preview_snippet(&slice, hit.line)
        } else {
            m
        }
    }
}

pub(crate) fn render_json(out: &Outcome, query: &str, k: usize, detail: Detail) -> String {
    let mut s = String::from("{\"query\":");
    s.push_str(&json_str(query));
    s.push_str(&format!(",\"k\":{k}"));
    s.push_str(&format!(",\"mode\":\"{}\"", out.mode));
    s.push_str(&format!(",\"est_seconds\":{:.2}", out.est_seconds));
    s.push_str(&format!(",\"files\":{}", out.files));
    s.push_str(&format!(",\"suppressed_same_file\":{}", out.suppressed_same_file));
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
        match (hit.leg_vec, hit.leg_lex) {
            (Some(v), Some(l)) => {
                s.push_str(&format!(",\"legs\":{{\"vector\":{},\"lexical\":{}}}", v, l))
            }
            (Some(v), None) => s.push_str(&format!(",\"legs\":{{\"vector\":{},\"lexical\":null}}", v)),
            (None, Some(l)) => s.push_str(&format!(",\"legs\":{{\"vector\":null,\"lexical\":{}}}", l)),
            (None, None) => s.push_str(",\"legs\":{\"vector\":null,\"lexical\":null}"),
        }
        match hit.cosine {
            Some(c) => s.push_str(&format!(",\"cosine\":{:.4}", c)),
            None => s.push_str(",\"cosine\":null"),
        }
        match hit.bm25 {
            Some(b) => s.push_str(&format!(",\"bm25\":{:.4}", b)),
            None => s.push_str(",\"bm25\":null"),
        }
        s.push_str(&format!(",\"rrf\":{:.6}", hit.rrf));
        match detail {
            Detail::Snippet => {
                let m = snippet_for(hit, query);
                s.push_str(&format!(
                    ",\"match\":{{\"line\":{},\"text\":{},\"synthetic\":{}}}",
                    m.line,
                    json_str(&m.text),
                    m.synthetic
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
    // reports rerank=0 embedder_load=0 — machine-checkable, like every
    // other elided stage in this codebase.
    s.push_str(&format!(
        ",\"timings_ms\":{{\"walk\":{},\"static\":{},\"fts\":{},\"rerank\":{},\"embedder_load\":{},\"session_load\":{},\"tokenizer_load\":{},\"daemon\":{},\"via_daemon\":{},\"total\":{}}}",
        out.timings.walk,
        out.timings.static_ms,
        out.timings.fts,
        out.timings.rerank,
        out.timings.embedder_load,
        out.timings.session_load,
        out.timings.tokenizer_load,
        out.timings.daemon,
        out.timings.via_daemon,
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
        println!("{:>2}. {}:{}-{} (cos {:>5.3})", rank + 1, hit.path, hit.line, hit.line_end, hit.cosine.unwrap_or(0.0));
        match detail {
            Detail::Full => {
                for line in hit.body.lines().take(12) {
                    println!("    | {line}");
                }
            }
            Detail::Snippet => {
                let m = snippet_for(hit, query);
                let tag = if m.synthetic { "~" } else { ">" };
                println!("    {tag} {}: {}", m.line, m.text);
            }
            Detail::Paths => {}
        }
    }
}
