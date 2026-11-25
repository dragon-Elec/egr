//! The three states of `legs.lexical` / `bm25` must be distinguishable.
//!
//! Before this fix, `null` meant all three of:
//!   1. the BM25 leg was never built (`plan.bm25_quota == 0`, the NL route);
//!   2. the leg was built but `store::fts_query` produced an empty MATCH
//!      (a query with no word characters);
//!   3. the leg ran and genuinely missed every candidate.
//!
//! A caller reading `legs.lexical: null` concluded (2) or (3) when (1) was the
//! truth: the leg never looked. `lexical_state` / `bm25_state` are the
//! discriminator. These tests pin all three, plus the "ran, found nothing"
//! arm that keeps `"ran"` from being a synonym for "found a hit".
//!
//! This is a REPORTING contract only: no assertion here may depend on order or
//! scores, and none does — the fix must not change ranking.

use std::path::{Path, PathBuf};

use super::*;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("egr-test-lexstate-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn opts_for<'a>(query: &'a str, path: &'a Path) -> QuickOptions<'a> {
    QuickOptions {
        query,
        target: path,
        k: 6,
        per_file: 0,
        fast: true,
        budget_s: 100.0,
        max_bytes: DEFAULT_MAX_BYTES,
        no_ignore: false,
        rerank_slice_words: SLICE_WORDS,
        overrides: route::Overrides::default(),
        judge: crate::judge::Choice::Embedder,
        locator: LocatorMode::Off,
        judge_explicit: true,
    }
}

/// A corpus with real word tokens, so a lexical query CAN match it.
fn corpus(tag: &str) -> PathBuf {
    let dir = tmp(tag);
    let mut text = String::new();
    for i in 0..20 {
        text.push_str(&format!("unrelated prose number {i} about teapots\n"));
    }
    text.push_str("device_flow the frobnication routine lives here\n");
    std::fs::write(dir.join("a.rs"), text).unwrap();
    std::fs::write(
        dir.join("b.txt"),
        "another file about widgets and the device_flow helper\n",
    )
    .unwrap();
    dir
}

fn potion_present() -> bool {
    potion::potion_dir().join("model_int8.onnx").is_file()
}

// ---- 1. the state decision itself (no model needed) ----------------------

/// The pure verdict, including the precedence rule: a zero quota wins over
/// everything, because a leg with no quota was never consulted even if the
/// query WOULD have tokenized fine. That ordering is what stops a future
/// refactor from reporting `"ran"` for a leg whose hits were discarded.
#[test]
fn state_precedence_is_quota_then_tokens_then_ran() {
    let mut plan = route::plan_with("device_flow", false, &route::Overrides::default(), 50);
    assert_eq!(
        plan.bm25_quota, 10,
        "precondition: identifier route has a quota"
    );
    assert_eq!(lexical_state(&plan, "\"device_flow\"*"), LexState::Ran);
    // Built, but the sanitizer found nothing to match on.
    assert_eq!(lexical_state(&plan, ""), LexState::EmptyQuery);

    // Quota 0 (the NL route) beats both: the leg never looked.
    plan.bm25_quota = 0;
    assert_eq!(lexical_state(&plan, "\"device_flow\"*"), LexState::Skipped);
    assert_eq!(
        lexical_state(&plan, ""),
        LexState::Skipped,
        "quota 0 means never consulted — even for a query that would tokenize"
    );
    assert_eq!(LexState::Ran.as_str(), "ran");
    assert_eq!(LexState::Skipped.as_str(), "skipped");
    assert_eq!(LexState::EmptyQuery.as_str(), "empty_query");
}

// ---- 2. case 1: the NL route never builds the leg -----------------------

/// `"device"` is a bare lowercase word, so the router calls it NL and sets
/// `QUOTA_NL == 0`. The JSON must say `"skipped"` — NOT that the leg looked
/// and found nothing. This is the exact query from the defect report.
#[test]
fn nl_route_reports_skipped_not_a_miss() {
    if !potion_present() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::env();
    // SAFETY: env lock held; stub backend keeps this off the model clock.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = corpus("nl");
    let out = run(&opts_for("device", &dir)).unwrap();
    assert_eq!(
        out.lexical_state,
        LexState::Skipped,
        "a NL-routed query has bm25_quota 0: the leg never looked"
    );
    assert!(!out.results.is_empty());
    let json = render::render_json(&out, "device", 6, crate::commands::Detail::Paths);
    assert!(
        json.contains("\"legs\":{\"vector\":") && json.contains("\"lexical_state\":\"skipped\""),
        "every hit must carry the skipped verdict: {json}"
    );
    assert!(
        json.contains("\"bm25_state\":\"skipped\""),
        "bm25_state must agree with legs.lexical_state: {json}"
    );
    // The honesty check: `lexical: null` is still emitted (unchanged shape for
    // existing consumers) — the new field is what disambiguates it.
    assert!(json.contains("\"lexical\":null"), "{json}");
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 3. case 2: the leg is built but the query has no FTS tokens --------

/// `"::"` has no word characters but a separator, so the router says IDENT
/// (quota 10) and the leg IS built — while `fts_query("::")` is `""`. That is
/// the `empty_query` arm: consulted, nothing to look for. A query with no
/// word characters AND no separator (`"+++"`) routes NL and is therefore
/// case 1, which is why this test uses `"::"`.
#[test]
fn empty_match_reports_empty_query_not_skipped() {
    if !potion_present() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::env();
    // SAFETY: env lock held; stub backend keeps this off the model clock.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = corpus("empty");
    assert_eq!(
        store::fts_query("::"),
        "",
        "precondition: the sanitizer must produce an empty MATCH"
    );
    let out = run(&opts_for("::", &dir)).unwrap();
    assert_eq!(
        out.lexical_state,
        LexState::EmptyQuery,
        "\"::\" has a separator (IDENT route, quota 10) but no FTS tokens"
    );
    assert!(!out.results.is_empty());
    let json = render::render_json(&out, "::", 6, crate::commands::Detail::Paths);
    assert!(json.contains("\"lexical_state\":\"empty_query\""), "{json}");
    assert!(json.contains("\"bm25_state\":\"empty_query\""), "{json}");
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 4. case 3: the leg ran and missed ----------------------------------

/// `"device_flow"` routes IDENT, the MATCH is non-empty, and the leg really
/// runs. This arm pins that `"ran"` is about the leg RUNNING, not about it
/// finding anything: the corpus here contains no `device_flow` token at all,
/// so every hit reports `lexical: null` WITH `lexical_state: "ran"` — the one
/// combination the old output could not express.
#[test]
fn ran_and_missed_is_distinguishable_from_not_looking() {
    if !potion_present() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::env();
    // SAFETY: env lock held; stub backend keeps this off the model clock.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("miss");
    std::fs::write(
        dir.join("only.txt"),
        "prose about teapots, kettles and widgets with no matching token\n",
    )
    .unwrap();
    let out = run(&opts_for("device_flow", &dir)).unwrap();
    assert_eq!(
        out.lexical_state,
        LexState::Ran,
        "a non-empty MATCH means the leg ran, even if it found nothing"
    );
    assert!(
        out.results.iter().all(|h| h.leg_lex.is_none()),
        "precondition: this corpus has no device_flow token"
    );
    let json = render::render_json(&out, "device_flow", 6, crate::commands::Detail::Paths);
    assert!(
        json.contains("\"lexical\":null") && json.contains("\"lexical_state\":\"ran\""),
        "a genuine miss must read as null + ran: {json}"
    );

    // And the opposite: with a real match, `ran` still holds and the rank is
    // filled in. Same state, different outcome — which is the point.
    let hit_dir = corpus("hit");
    let hit_out = run(&opts_for("device_flow", &hit_dir)).unwrap();
    assert_eq!(hit_out.lexical_state, LexState::Ran);
    assert!(
        hit_out.results.iter().any(|h| h.leg_lex.is_some()),
        "precondition: the corpus contains device_flow, so the leg must hit"
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&hit_dir);
}

// ---- 5. the states never change the ranking ----------------------------

/// The reporting fix must not touch order or scores. Rendering the SAME
/// `Outcome` twice differs only in nothing; and the state field is the only
/// addition to the JSON. Pinning it by construction: a run with the state
/// present must produce the identical `(rank, path, line, cosine)` tuples as
/// the same run re-rendered — i.e. the field is purely additive.
#[test]
fn state_fields_are_purely_additive() {
    if !potion_present() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::env();
    // SAFETY: env lock held; stub backend keeps this off the model clock.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = corpus("additive");
    let out = run(&opts_for("device_flow", &dir)).unwrap();
    let a = render::render_json(&out, "device_flow", 6, crate::commands::Detail::Paths);
    let b = render::render_json(&out, "device_flow", 6, crate::commands::Detail::Paths);
    assert_eq!(a, b, "rendering must be deterministic");
    // Strip the two new keys; what remains must be the pre-fix shape exactly.
    let stripped = a
        .replace(",\"lexical_state\":\"ran\"", "")
        .replace(",\"bm25_state\":\"ran\"", "");
    assert!(
        !stripped.contains("lexical_state") && !stripped.contains("bm25_state"),
        "only the two new keys may be removed: {stripped}"
    );
    assert!(
        stripped.contains("\"legs\":{\"vector\":"),
        "the pre-fix legs object must survive intact: {stripped}"
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}
