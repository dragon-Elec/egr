//! Query-shape predicate tests (the 2026-11-20 misrouting fix).
//!
//! Before the fix, `mixed_case = has_upper && has_lower` over the WHOLE query
//! and `'.'` as a path separator routed every capitalised English sentence to
//! the identifier leg. Measured: CoREB 120/120 identifier, NL 0/120, and a real
//! user typing "Where is the config file?" got the identifier leg.

use super::{Overrides, UNION_CAP, UNION_CAP_NL_LARGE, identifierish, nl_deep_enough, plan_with};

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
        // A dot between NAMES is still a separator after the interior-dot fix.
        "main.c",
        "BeautifulSoup html.parser",
        "192.168.1.1",
        "0..10",
    ] {
        assert!(identifierish(q), "must stay identifier-ish: {q:?}");
    }
}

/// The other side of the same line: a sentence PERIOD is not a separator, and
/// neither is a dot with no name in front of it. This is the 2026-11-23 half of
/// the 2026-11-20 predicate fix (`t.contains('.')` made
/// `Where is the config file.` identifier-ish while the identical sentence
/// ending in `?` routed NL).
#[test]
fn a_sentence_period_is_not_a_path_separator() {
    for q in [
        "Where is the config file.",
        "Where is the config file?",
        "step 2. run",
        "e.g. this",
        "file.",
    ] {
        assert!(!identifierish(q), "a period is not a path separator: {q:?}");
    }
    // `part 2` is the NAMED false positive of the short-with-digit clause: a
    // two-word phrase with a count in it routes identifier-ish on purpose
    // (see the comment on that clause).
    assert!(identifierish("part 2"));
}

/// `t.len()` is BYTES; the SCREAMING bound is 40 CHARS. This pins the reach:
/// the bound only decides when no other clause fires. `interior_cap` holds any
/// token with a second uppercase letter, and the short-with-digit clause holds
/// any 1-2-word digit query, so the diverging shape is 3+ words of one
/// multibyte capital followed by digits. 38 chars / 41 bytes is identifier-ish;
/// 41 chars is over the bound.
#[test]
fn all_caps_is_bounded_in_chars_not_bytes() {
    let w11 = format!("Ä{}", "1".repeat(11)); // 12 chars, 13 bytes
    let under = format!("{w11} {w11} {w11}");
    assert_eq!(under.chars().count(), 38);
    assert_eq!(under.len(), 41, "38 chars, 41 bytes");
    assert!(
        identifierish(&under),
        "the bound must count CHARS: 38 chars is under it, 41 bytes is not over"
    );
    let w12 = format!("Ä{}", "1".repeat(12));
    let over = format!("{w12} {w12} {w12}");
    assert_eq!(over.chars().count(), 41);
    assert!(!identifierish(&over), "41 chars is over the bound");
    // The bound does NOT bound the 6-word gate in general: an all-caps PHRASE
    // of 5 words is held by `interior_cap` (letter 1 of each word is
    // uppercase), so a 54-char one is still identifier-ish even above 40.
    let long_phrase = "MAKEAAAAAA BUILDAAAAA INSTALLAAA TESTAAAAAA PACKAGESAA";
    assert!(long_phrase.len() > 40);
    assert_eq!(long_phrase.split_whitespace().count(), 5);
    assert!(
        identifierish(&long_phrase),
        "all-caps words are held by interior_cap, not by the length bound"
    );
}

// ---- the depth conditional (bench/depth-gate/) --------------------------

#[test]
fn threshold_is_twice_the_union_cap() {
    assert!(!nl_deep_enough(2 * UNION_CAP - 1, UNION_CAP));
    assert!(nl_deep_enough(2 * UNION_CAP, UNION_CAP));
    // A user who raises the cap raises the threshold with it.
    assert!(!nl_deep_enough(100, 60));
    assert!(nl_deep_enough(120, 60));
    // The cap the DEEP route selects is 40, so the shipped threshold is 80.
    assert!(!nl_deep_enough(79, UNION_CAP_NL_LARGE));
    assert!(nl_deep_enough(80, UNION_CAP_NL_LARGE));
}

#[test]
fn nl_query_deepens_only_above_the_threshold() {
    let ov = Overrides::default();
    let small = plan_with("how does the chunker split words", false, &ov, 79);
    assert_eq!(small.static_depth, 25);
    assert_eq!(
        small.union_cap, UNION_CAP,
        "small corpora keep the shipped cap"
    );
    // The widened route reproduces the MEASURED configuration: depth 40 AND
    // cap 40. At cap 28 the truncation would cut ranks 29-33 of the band.
    let deep = plan_with("how does the chunker split words", false, &ov, 80);
    assert_eq!(deep.static_depth, 40);
    assert_eq!(deep.union_cap, 40);
}

/// DEFECT 1, pinned at the boundary: `deep` is decided against the cap the deep
/// route SELECTS (40), so the threshold is 80 — not `2 * UNION_CAP` (56).
/// 79 chunks must therefore still run depth 25 / cap 28, which is the
/// configuration the probe's 50-chunk measurement supports (44/48).
#[test]
fn the_deep_threshold_is_twice_the_cap_the_deep_route_selects() {
    let ov = Overrides::default();
    let below = plan_with("how does the chunker split words", false, &ov, 79);
    assert_eq!(below.static_depth, 25, "79 chunks must NOT deep-route");
    assert_eq!(below.union_cap, UNION_CAP);
    assert_eq!(below.bm25_quota, 0, "still the NL route, just shallow");
    let at = plan_with("how does the chunker split words", false, &ov, 80);
    assert_eq!(at.static_depth, 40, "80 chunks deep-routes");
    assert_eq!(at.union_cap, 40);
}

/// An explicit cap defines the cap, so it defines the threshold with it — and
/// it wins for the cap itself in both bands. `--union-cap 40` must NOT deepen a
/// 56-chunk corpus (it did before: the threshold read 56 from `UNION_CAP` while
/// the route still selected depth 40).
#[test]
fn an_explicit_union_cap_moves_the_threshold_with_it() {
    let ov = Overrides {
        union_cap: Some(40),
        ..Default::default()
    };
    for n in [56usize, 79] {
        let p = plan_with("how does the chunker split words", false, &ov, n);
        assert_eq!(p.static_depth, 25, "under the threshold at n={n}");
        assert_eq!(p.union_cap, 40, "the stated cap wins at n={n}");
    }
    let p = plan_with("how does the chunker split words", false, &ov, 80);
    assert_eq!(p.static_depth, 40, "2 * 40 = 80 deep-routes");
    assert_eq!(p.union_cap, 40);
}

#[test]
fn identifier_queries_never_deepen_at_any_corpus_size() {
    let ov = Overrides::default();
    for n in [1usize, 50, 56, 1000, 100_000] {
        let p = plan_with("getUserById", false, &ov, n);
        assert_eq!(p.static_depth, 15, "identifier depth at n={n}");
        assert_eq!(p.bm25_quota, 10, "identifier quota at n={n}");
        assert_eq!(p.union_cap, UNION_CAP, "identifier cap at n={n}");
    }
}

#[test]
fn explicit_overrides_beat_the_router_on_both_sides_of_the_threshold() {
    for n in [10usize, 2 * UNION_CAP, 100_000] {
        for q in ["how does the chunker split words", "getUserById"] {
            let ov = Overrides {
                static_depth: Some(33),
                union_cap: Some(28),
                ..Default::default()
            };
            let p = plan_with(q, false, &ov, n);
            assert_eq!(p.static_depth, 33, "explicit depth wins: {q} n={n}");
            assert_eq!(p.union_cap, 28, "explicit cap wins: {q} n={n}");
        }
    }
}

/// The predicate table as the docs describe it, printed so a reader can check
/// the claims against the real code path (`cargo test -- --nocapture`). Pins
/// the two doc claims that are easy to get wrong: an acronym routes identifier
/// (via the all-caps branch, which is load-bearing), and a two-word phrase with
/// a count in it does too (the named false positive).
#[test]
fn the_documented_predicate_table() {
    let ov = Overrides::default();
    let n = 50;
    for (q, expect_ident) in [
        ("Where is the config file.", false),
        ("Where is the config file?", false),
        ("docker push registry.example.com", true),
        ("BeautifulSoup html.parser", true),
        ("how does TLS work", true),
        ("EGR2 calibration scales", true),
        ("part 2", true),
    ] {
        let ident = identifierish(q);
        let p = plan_with(q, false, &ov, n);
        eprintln!(
            "{:<36} predicate={:<11} depth={:<2} quota={:<2} cap={:<2} {}",
            format!("{q:?}"),
            if ident { "identifier" } else { "nl" },
            p.static_depth,
            p.bm25_quota,
            p.union_cap,
            if ident { "<- identifier" } else { "<- NL" }
        );
        assert_eq!(ident, expect_ident, "predicate verdict for {q:?}");
    }
}

/// The probe corpus's scale is protected: depth 40 measured 44 vs 45 there.
#[test]
fn the_probe_scale_stays_on_the_shipped_configuration() {
    let p = plan_with(
        "which peripheral kept dropping and coming back",
        false,
        &Overrides::default(),
        50,
    );
    assert_eq!(p.static_depth, 25, "small-corpus NL must NOT deepen");
    assert_eq!(p.union_cap, UNION_CAP);
}
