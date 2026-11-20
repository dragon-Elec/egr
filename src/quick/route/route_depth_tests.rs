//! Query-shape predicate tests (the 2026-11-20 misrouting fix).
//!
//! Before the fix, `mixed_case = has_upper && has_lower` over the WHOLE query
//! and `'.'` as a path separator routed every capitalised English sentence to
//! the identifier leg. Measured: CoREB 120/120 identifier, NL 0/120, and a real
//! user typing "Where is the config file?" got the identifier leg.

use super::identifierish;

// ---- the predicate fix (2026-11-20) -------------------------------------

/// Before the fix, `mixed_case = has_upper && has_lower` over the whole query
/// and `'.'` as a path separator routed every capitalised English sentence to
/// the identifier leg. Measured: CoREB 120/120 identifier, NL 0/120.
#[test]
fn a_capitalised_sentence_routes_as_natural_language() {
    for q in [
        "Where is the config file?",
        "How does the chunker split words",
        // the two triggers that used to fire, together: a leading capital AND
        // a sentence period.
        "Given an m x n matrix 'loot' representing treasure values in a fortress.",
        "What does egr index do on a 2 GB tree?",
    ] {
        assert!(
            !identifierish(q),
            "a sentence must route NL regardless of capitalisation and periods: {q:?}"
        );
    }
}

/// A sentence that CONTAINS identifier tokens is still a sentence. Scoping the
/// token tests per-word was tried and was not enough: CoREB prose mentions
/// `hubs_count`, `S_i` and `scores[i]` and still routed 115/120 identifier.
#[test]
fn identifier_tokens_inside_prose_do_not_change_the_shape() {
    let q = "Given hubs_count hubs (0 to hubs_count-1), an allowance value, and a \
             directed weighted network, return the minimum cost to connect all hubs.";
    assert!(
        !identifierish(q),
        "prose mentioning snake_case is prose, not an identifier query"
    );
}

/// The genuine identifier shapes must be untouched by the fix — this is the
/// set the probe corpus relies on.
#[test]
fn identifier_shapes_survive_the_predicate_fix() {
    for q in [
        "getUserById",
        "src/commands/quick.rs",
        "HTTP_502",
        "EGR_NO_DAEMON",
        "EACCES",
        "SIGKILL",
        "max_chars",
        "access_token refresh_token",
        "docker push registry.example.com",
        "HashMap total_cmp",
        "rss_mb latency_ms",
        "device descriptor read/64",
    ] {
        assert!(identifierish(q), "must stay identifier-ish: {q:?}");
    }
}
