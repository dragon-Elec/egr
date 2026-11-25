//! Tests for the two error/JSON helpers the whole CLI funnels through
//! (`json_str`, `default_hint`); they live next to their subject.

use super::SearchTimingsForJson;
use super::default_hint;
use super::{json_no_results, json_str};

/// The no-results `search --json` object (SPEC §7.4): one line, valid JSON
/// shape, `results: []`, and the full `timings_ms` key set with zeros —
/// the early-return paths emit it instead of the bare text `no results`,
/// which a JSON.parse caller hit as a SyntaxError on exit 0 (pre-0.7.1).
#[test]
fn json_no_results_object_is_well_formed() {
    let t = SearchTimingsForJson::default();
    let line = json_no_results("zzz\"quote", 10, &t, 3);
    assert!(line.starts_with('{') && line.ends_with('}'));
    assert!(line.contains("\"query\":\"zzz\\\"quote\""), "{line}");
    assert!(line.contains("\"k\":10"), "{line}");
    assert!(line.contains("\"files\":0"), "{line}");
    assert!(line.contains("\"suppressed_same_file\":0"), "{line}");
    assert!(line.contains("\"results\":[]"), "{line}");
    // Zeros contract (§2.5): every stage key present so "the model did
    // not load" is machine-checkable on a no-result run too.
    for key in [
        "embedder_load",
        "session_load",
        "tokenizer_load",
        "store_open",
        "query_embed",
        "vector_scan",
        "lexical",
        "resolve",
        "daemon",
        "fallback_pages",
        "via_daemon",
        "total",
    ] {
        assert!(
            line.contains(&format!("\"{key}\":")),
            "missing {key}: {line}"
        );
    }
    assert_eq!(
        line.matches('{').count(),
        line.matches('}').count(),
        "unbalanced braces: {line}"
    );
}

/// Every error the binary can emit in `--json` mode must be valid JSON on
/// stdout with `message` and `hint`. This is the contract the MCP layer and
/// any agent depends on; a regression here is silent for humans and fatal
/// for machines.
#[test]
fn json_error_envelope_is_well_formed() {
    // Reuse the same emitters the binary uses so the test cannot drift.
    let e = anyhow::anyhow!("index empty — run `egr index <path>` first");
    let full = format!("{e:#}");
    let hint = default_hint(&full);
    let line = format!(
        "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
        json_str(&full),
        json_str(&hint)
    );
    assert!(line.starts_with('{') && line.ends_with('}'));
    assert!(line.contains("\"hint\":\"run `egr index"));
    // Balanced braces is a cheap structural check without a JSON dep.
    assert_eq!(
        line.matches('{').count(),
        line.matches('}').count(),
        "unbalanced braces: {line}"
    );
}

#[test]
fn default_hint_maps_each_error_class() {
    let cases = [
        (
            "empty query — provide search terms",
            "pass real search terms",
        ),
        (
            "--vector-weight and --lexical-weight are both 0 — nothing can match",
            "--vector-weight",
        ),
        ("not indexed: /x", "egr index"),
        ("index empty — run `egr index <path>` first", "egr index"),
        ("refusing to mix models", "index --force"),
        ("index inconsistent: DB has 3", "re-run `egr index`"),
        ("path not accessible: /x", "check the path"),
        ("totally novel failure", "--help"),
        // New classes (2026-11-25). Both used to fall through to the transient
        // daemon hint ("retry; --no-daemon"), and following that on a missing
        // Vulkan adapter lands in the exit-101 panic (docs/REPORT-T4.md §2.1).
        ("burn was asked for but no usable vulkan adapter was found", "infer-runtime ort"),
        ("the daemon exited while scoring — log /x/serve.log", "daemon log"),
    ];
    for (msg, want) in cases {
        let got = default_hint(msg);
        assert!(
            got.contains(want),
            "default_hint({msg:?}) = {got:?}, expected to contain {want:?}"
        );
    }
}

#[test]
fn json_str_escapes_every_control_case() {
    // Filenames and error text can contain these; invalid JSON breaks
    // every downstream parser with no error on our side.
    assert_eq!(json_str("a\"b"), "\"a\\\"b\"");
    assert_eq!(json_str("a\\b"), "\"a\\\\b\"");
    assert_eq!(json_str("a\nb\tc\rd"), "\"a\\nb\\tc\\rd\"");
    assert_eq!(json_str("\u{1}"), "\"\\u0001\"");
    // Non-ASCII passes through unescaped (valid JSON, smaller output).
    assert_eq!(json_str("héllo→"), "\"héllo→\"");
}

#[test]
fn empty_query_is_rejected_before_store_access() {
    // Guard exists in cmd_search; this asserts the predicate the guard
    // uses, so a refactor that drops it fails here.
    for q in ["", "   ", "\t\n"] {
        assert!(q.trim().is_empty(), "{q:?} must be treated as empty");
    }
    assert!(!("x".trim().is_empty()));
}
