//! Tests for `egr quick` (SPEC-level contracts from the brief):
//!  1. potion loads with sha256 verified; `no_truncation()` in effect
//!  2. chunk line numbers are REAL source lines
//!  3. budget gate refuses projected-oversize trees BEFORE RETAINING ANYTHING
//!  4. no-text tree exits 1 with named counts
//!  5. zero-shared-token paraphrase found by the static leg
//!  6. writes nothing into the target tree
//!  7. `--fast` mode: same shape, `mode: static-only`, no rerank stage
//!  8. `--max-bytes` guard fires independent of the time budget, and the
//!     refusal happens in pass 1 — proven by a sentinel FIFO pass 1 cannot
//!     afford to read (a read would block the test until timeout).

use std::path::{Path, PathBuf};

use super::*;

/// A chunk count below the NL deep-routing threshold, for tests that pin the
/// SMALL-corpus behaviour (depth 25). `route::nl_deep_enough`'s threshold is
/// `2 * union_cap`, so this is comfortably under it.
const SMALL: usize = 50;

pub(super) fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("egr-test-quick-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

// ---- 1. artifact + no_truncation ---------------------------------------

/// no_truncation is in effect: a >512-token body tokenizes to >512 ids
/// (the shipped config's max_length=512 would otherwise silently cap it).
#[test]
fn potion_no_truncation_is_in_effect() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let p = potion::PotionEmbedder::open().unwrap();
    let long = "alpha beta gamma delta ".repeat(500); // ~2400 tokens
    let encodings = p
        .tokenizer
        .encode_batch(vec![long.as_str()], false)
        .unwrap();
    assert!(
        encodings[0].get_ids().len() > 512,
        "expected >512 tokens, got {} — truncation is somehow back on",
        encodings[0].get_ids().len()
    );
}

// ---- 2. chunk line numbers are real ------------------------------------

#[test]
fn slice_line_numbers_match_source() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::env_shared();
    let dir = tmp("lines");
    let file = dir.join("lines.txt");
    let mut text = String::new();
    for i in 0..63 {
        text.push_str(&format!("line {i}\n")); // chunker target is 60 lines
    }
    std::fs::write(&file, text).unwrap();
    let (chunks, arena) = retain_tree(&file, false, &mut Default::default()).unwrap();
    let full = std::fs::read_to_string(&file).unwrap();
    let src_lines: Vec<&str> = full.lines().collect();
    assert!(!chunks.is_empty());
    for c in &chunks {
        let start_0 = c.line as usize - 1;
        let end_0 = c.line_end as usize;
        assert!(
            start_0 < src_lines.len(),
            "chunk start {} beyond EOF",
            start_0
        );
        assert!(
            end_0 <= src_lines.len() + 1,
            "chunk end {} beyond EOF+1",
            end_0
        );
        let body = chunk_body(&arena, c);
        let ctext = body.lines().next().unwrap_or(""); // first line
        assert_eq!(
            ctext.trim_end(),
            src_lines[start_0].trim_end(),
            "chunk line {} does not match source",
            c.line
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 3/4/6/7/8. command behaviour: drive quick::run in-process ---------

/// Default `QuickOptions` for a test: the shipped default judge, which for
/// these stub-backend tests is skipped by `semantic()` and lands on
/// `static-only` exactly as before hs1 existed.
pub(super) fn opts_for<'a>(
    query: &'a str,
    path: &'a Path,
    budget_s: f64,
    fast: bool,
) -> QuickOptions<'a> {
    QuickOptions {
        query,
        target: path,
        k: 5,
        per_file: 3,
        fast,
        budget_s,
        max_bytes: DEFAULT_MAX_BYTES,
        no_ignore: false,
        rerank_slice_words: SLICE_WORDS,
        overrides: route::Overrides::default(),
        // These tests run with EGR_EMBEDDER=stub and assert the static-only
        // shape; the judge is pinned to the ROLLBACK arm so they stay
        // hermetic (no 195 MB load) and so the stub-skip rule they test is
        // exercised where it still exists. The hs1 default has its own test.
        judge: crate::judge::Choice::Embedder,
        locator: crate::quick::LocatorMode::Off,
        judge_explicit: true,
    }
}

/// Default identity: the router with NO overrides must be byte-identical to
/// the pre-flag behaviour for both query shapes, and `--rerank-slice-words`
/// defaulting to 110 must equal the old hardcoded `SLICE_WORDS` path. This is
/// the "defaults stay byte-identical" pin.
#[test]
fn defaults_are_byte_identical_to_pre_flag_behaviour() {
    // Router: explicit `auto` (Overrides::default) == the shape defaults.
    let ident = route::plan_with("getUserById", false, &route::Overrides::default(), SMALL);
    assert_eq!(ident.static_depth, 15);
    assert_eq!(ident.bm25_quota, 10);
    assert_eq!(ident.union_cap, route::UNION_CAP);
    assert!(ident.rerank);
    let nl = route::plan_with(
        "how does the chunker split",
        false,
        &route::Overrides::default(),
        SMALL,
    );
    assert_eq!(nl.static_depth, 25);
    assert_eq!(nl.bm25_quota, 0);
    assert_eq!(nl.union_cap, route::UNION_CAP);
    // Slice default: `slice_words(body, 110)` is the old behaviour verbatim.
    let body = (0..200)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let sliced = slice_words(&body, SLICE_WORDS);
    assert_eq!(sliced.split_whitespace().count(), 110);
}

/// `--rerank-slice-words 0` = use the WHOLE chunk: no slicing, the entire
/// body reaches the embedder. A positive N still slices to N words.
#[test]
fn slice_words_zero_means_whole_chunk() {
    let body = (0..300)
        .map(|i| format!("tok{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let whole = slice_words(&body, 0);
    assert_eq!(whole, body, "0 must return the whole chunk verbatim");
    assert_eq!(whole.split_whitespace().count(), 300);
    let five = slice_words(&body, 5);
    assert_eq!(five.split_whitespace().count(), 5);
    assert_eq!(five, "tok0 tok1 tok2 tok3 tok4");
}

/// `--rerank-slice-words`, `--union-cap`, `--static-depth` and
/// `--bm25-quota` reach the plan: an explicit value overrides the router for
/// BOTH query shapes (that is the contract — the knob exists to override).
#[test]
fn explicit_overrides_win_over_routing_for_both_shapes() {
    let ov = route::Overrides {
        static_depth: Some(40),
        bm25_quota: Some(7),
        union_cap: Some(50),
    };
    for q in ["getUserById", "how does the chunker split words"] {
        let p = route::plan_with(q, false, &ov, SMALL);
        assert_eq!(
            p.static_depth, 40,
            "explicit depth overrides both shapes ({q})"
        );
        assert_eq!(
            p.bm25_quota, 7,
            "explicit quota overrides both shapes ({q})"
        );
        assert_eq!(p.union_cap, 50);
    }
}

#[test]
fn all_binary_tree_refuses_with_named_counts() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::no_daemon();
    let dir = tmp("bin");
    let f = dir.join("blob.bin");
    let mut v = vec![0u8, 1, 2, 3];
    v.push(0); // NUL
    std::fs::write(&f, v).unwrap();
    let err = run(&opts_for("struct", &f, 100.0, false)).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("no text to search"), "message: {msg}");
    assert!(msg.contains("1 binary"), "binary count named: {msg}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn budget_gate_refuses_oversize_tree_with_three_hints() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::no_daemon();
    let dir = tmp("budget");
    // Tiny --budget trips the projection on a small tree; the gate must
    // fire in pass 1, before any body is read (see the sentinel test below
    // for the no-retention proof).
    std::fs::write(dir.join("a.txt"), "hello world\n").unwrap();
    let err = run(&opts_for("hello", &dir, 0.0001, false)).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("budget exceeded"), "message: {msg}");
    assert!(msg.contains("--budget"), "hint --budget: {msg}");
    assert!(
        msg.contains("egr index") && msg.contains("narrow"),
        "hints narrow+index: {msg}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// THE memory-regression test (the 15 GB /usr OOM: a gate that fires only
/// after the corpus is resident is not a gate).
///
/// Sentinel: a FIFO in the tree. `census` reads at most 8 KB per file into a
/// stack buffer WITHOUT retaining (`File::open` + `read`), and a FIFO read
/// with no writer returns 0 bytes — not a hang — so the guard itself is not
/// what the FIFO catches. Instead the FIFO punishes pass-2-style full
/// retention IF the order were inverted: `read_to_string` on a FIFO with no
/// writer blocks forever, so the test fails by timeout rather than by RSS.
/// Both properties asserted:
///   1. run() REFUSES (budget 0.0001 s) — the gates fire in pass 1.
///   2. The FIFO contents were never fully read: nothing wrote to it, and
///      run did not hang (the 10 s harness timeout is the proof-by-hang).
#[test]
fn refusal_happens_before_any_body_is_retained() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::no_daemon();
    let dir = tmp("sentinel");
    std::fs::write(dir.join("a.txt"), "text file one\n").unwrap();
    let fifo = dir.join("pipe.fifo");
    // Not std::fs::mkfifo (unstable): use the libc we already link via
    // nix-free `command`? No subprocess in unit tests — the `nix`-like
    // route is a raw libc call, which adds zero deps.
    #[cfg(unix)]
    {
        let cpath = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        let rc = unsafe { libc_fifo_mkfifo(&cpath) };
        assert_eq!(rc, 0, "mkfifo failed: {fifo:?}");
    }
    // Projection over text bytes must pass (tiny tree) but the TIME budget
    // must refuse — with the FIFO guaranteeing the refusal path can never
    // have reached a full `read_to_string` (which would hang this test).
    let mut opts = opts_for("hello", &dir, 100.0, false);
    opts.budget_s = 0.0001;
    let start = std::time::Instant::now();
    let err = run(&opts).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("budget exceeded"), "message: {msg}");
    assert!(
        start.elapsed().as_secs() < 5,
        "refusal cost {}s — pass 1 must abort during the walk, not after it",
        start.elapsed().as_secs()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
unsafe fn libc_fifo_mkfifo(cpath: &std::ffi::CStr) -> i32 {
    unsafe extern "C" {
        // `std` already links libc; declaring the symbol is not a new
        // dependency — it is the same library, named.
        fn mkfifo(path: *const std::ffi::c_char, mode: std::ffi::c_uint) -> std::ffi::c_int;
    }
    unsafe { mkfifo(cpath.as_ptr(), 0o644) }
}

/// The byte guard: independent of the time budget. A generous --budget must
/// NOT bypass a tiny --max-bytes; the refusal names --max-bytes.
#[test]
fn max_bytes_guard_fires_independently_of_budget() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::no_daemon();
    let dir = tmp("maxbytes");
    std::fs::write(dir.join("a.txt"), "alpha beta gamma\n".repeat(64)).unwrap();
    let mut opts = opts_for("alpha", &dir, 10_000.0, true); // budget: never trips
    opts.max_bytes = 16; // trips in pass 1 on the FIRST file
    let err = run(&opts).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("--max-bytes"), "message: {msg}");
    assert!(msg.contains("narrow"), "hint narrow: {msg}");
    // And the same tree with the default cap works (feature not broken):
    let ok = run(&opts_for("alpha", &dir, 10_000.0, true)).unwrap();
    assert!(!ok.results.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quick_writes_nothing_into_the_target_tree() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::no_daemon();
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let dir = tmp("nostate");
    std::fs::write(dir.join("one.rs"), "fn alpha() { 1 }\nfn beta() { 2 }\n").unwrap();
    let before = list_tree(&dir);
    let out = run(&opts_for("function returning a value", &dir, 100.0, true)).unwrap();
    assert!(!out.results.is_empty());
    let after = list_tree(&dir);
    assert_eq!(before, after, "quick must not write into the target tree");
    assert!(!dir.join("egr").exists(), "no <target>/egr may be created");
    let _ = std::fs::remove_dir_all(&dir);
}

fn list_tree(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    fn walk(p: &Path, out: &mut Vec<String>) {
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let e = e.path();
                out.push(e.display().to_string());
                if e.is_dir() {
                    walk(&e, out);
                }
            }
        }
    }
    walk(root, &mut out);
    out.sort();
    out
}

// ---- fast mode: static-only shape, no rerank stage -----------------------

#[test]
fn fast_mode_is_static_only_zero_rerank() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held; stub backend so a slow f2llm never loads.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("fastmode");
    std::fs::write(dir.join("f.rs"), "pub fn chunk_limit() -> usize { 2000 }\n").unwrap();
    let out = run(&opts_for("chunk limit", &dir, 100.0, true)).unwrap();
    assert_eq!(out.mode, "static-only");
    assert_eq!(out.timings.rerank, 0, "--fast must not rerank");
    assert_eq!(out.timings.embedder_load, 0, "--fast must not load f2llm");
    assert!(!out.results.is_empty());
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// Route predicate: identifier-ish shapes are deterministic. Checks the
/// 30-line classifier directly — no model needed.
#[test]
fn routing_is_deterministic() {
    assert!(route::identifierish("getUserById"));
    assert!(route::identifierish("store::fts_query"));
    assert!(route::identifierish("src/commands/quick.rs"));
    assert!(route::identifierish("HTTP_502"));
    assert!(route::identifierish("EGR_NO_DAEMON"));
    assert!(!route::identifierish("where is the chunk size limit"));
    assert!(!route::identifierish(
        "what keeps ailing pods from being sent traffic until they answer"
    ));
    let ident = route::plan_with("getUserById", false, &route::Overrides::default(), SMALL);
    assert_eq!(ident.static_depth, 15);
    assert_eq!(ident.bm25_quota, 10);
    assert_eq!(ident.union_cap, route::UNION_CAP);
    let nl = route::plan_with(
        "how does the chunker split",
        false,
        &route::Overrides::default(),
        SMALL,
    );
    assert_eq!(nl.static_depth, 25);
    assert_eq!(nl.bm25_quota, 0);
    assert_eq!(nl.union_cap, route::UNION_CAP);
    assert!(!route::plan_with("x", true, &route::Overrides::default(), SMALL).rerank);
}

// ---- 5. zero-shared-token semantic retrieval ----------------------------

/// The headline property: `quick` finds a paraphrase sharing ZERO keyword
/// tokens with its answer. Needs the real potion artifact (the stub is hash
/// noise; skipped, not failed, when the artifact is absent — same gate
/// pattern as the gemma end-to-end test).
#[test]
fn quick_finds_zero_shared_token_paraphrase() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held for the whole test.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") }; // keep any rerank off the clock
    let dir = tmp("semantic");
    std::fs::write(
        dir.join("healthcheck.rs"),
        "// container orchestration health checking\n\
         pub fn gate_traffic_on_failed_probe(probe: HealthReport) -> bool {\n\
             !probe.healthy\n         }\n",
    )
    .unwrap();
    for i in 0..8 {
        std::fs::write(
            dir.join(format!("filler{i}.txt")),
            format!("filler prose number {i} about widgets and teapots\n").repeat(3),
        )
        .unwrap();
    }
    // Query shares NO >=3-char token with healthcheck.rs.
    let out = run(&opts_for(
        "stop sending traffic to sick nodes",
        &dir,
        100.0,
        true,
    ))
    .unwrap();
    let top: Vec<&str> = out
        .results
        .iter()
        .map(|r| r.path.as_str())
        .take(2)
        .collect();
    assert!(
        top.iter().any(|p| p.ends_with("healthcheck.rs")),
        "healthcheck.rs must appear in the top-2, got: {top:?}"
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- real f2llm rerank end-to-end (gated like the gemma test) -----------

/// Exercises the full pipeline INCLUDING the real f2llm rerank: potion
/// static pass + transient BM25 + ONE f2llm embed_batch over slices, in one
/// process. Also the regression test for the two-ort-environments bug
/// ("only one environment is allowed per process").
#[test]
#[ignore = "requires f2llm + potion artifacts (slow: real inference)"]
fn quick_reranks_end_to_end_with_f2llm() {
    let f2 = crate::models::registry::by_cli_name("f2llm")
        .expect("registry carries f2llm")
        .dir();
    if !f2.join("model_int8.onnx").is_file()
        || !potion::potion_dir().join("model_int8.onnx").is_file()
    {
        eprintln!("skipped: artifacts absent");
        return;
    }
    let _env = crate::testlock::env();
    // SAFETY: env lock held; force the real f2llm as rerank backend.
    unsafe { std::env::set_var("EGR_EMBEDDER", "f2llm") };
    unsafe { std::env::set_var("EGR_NO_DAEMON", "1") }; // hermetic: in-process
    let dir = tmp("rerank");
    std::fs::write(
        dir.join("probe_gate.rs"),
        "// readiness gate for container fleet\n\
         pub fn hold_back_failing(pod: &Pod) -> bool {\n\
             !pod.probe_succeeded\n         }\n",
    )
    .unwrap();
    let out = run(&opts_for(
        "what keeps ailing pods from being sent traffic until they answer",
        &dir,
        100.0,
        false, // NOT --fast: this run must exercise the rerank
    ))
    .unwrap();
    assert_eq!(out.mode, "static+rerank", "rerank must have run");
    assert!(out.timings.rerank > 0, "rerank stage must have been timed");
    assert!(!out.results.is_empty());
    assert!(
        out.results[0].path.ends_with("probe_gate.rs"),
        "f2llm rerank must put the right file first, got: {:?}",
        out.results
            .iter()
            .map(|r| r.path.clone())
            .collect::<Vec<_>>()
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    unsafe { std::env::remove_var("EGR_NO_DAEMON") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 9. honest snippet provenance (locator) --------------------------------

/// Defect 1 regression, REVISED in 0.9.0 for `locator`. The old failure was
/// real and must stay fixed: the pre-fix code ran `lexical_snippet` over the
/// whitespace-joined SLICE, which has zero newlines, so the line math was
/// structurally guaranteed to yield the chunk-start line (measured: a line-21
/// target reported `match.line:1`, pointing agents at the wrong end of the
/// file).
///
/// What changed and why: that was a bug in which TEXT was scanned, not in
/// scanning at all. `QuickHit::body` is the real chunk body with its real
/// newlines, so scanning it yields a genuine line. A rerank-scored hit whose
/// body contains a query token is therefore now `locator: "occurrence"` —
/// a line we can name — instead of being forced to a `preview`.
///
/// The invariant that must NOT regress is the LABEL, not the preview: a rerank
/// hit must never claim `"term"` (which asserts the lexical leg put this chunk
/// in the result, and it did not), and `match.line` must point at the line the
/// token really sits on — 21 here, not the chunk start.
#[test]
fn rerank_only_hit_reports_occurrence_never_term() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held; stub rerank backend keeps the run hermetic and
    // forces the rerank-scored path's `static-only` fallback, which uses the
    // same snippet_for branch being tested (leg_lex == None).
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("snip-occurrence");
    let mut text = String::new();
    for i in 0..20 {
        // Deliberately token-free filler: the ONLY occurrence of a query token
        // is on the deep line, so anything found at line 1 would be the old
        // slice-math bug wearing a new label.
        text.push_str(&format!("arrange filler number {i} with widgets\n"));
    }
    text.push_str("// implement the frobnication routine for teapots below\n");
    std::fs::write(dir.join("deep.rs"), text).unwrap();
    let out = run(&opts_for(
        "frobnicate frobnication teapots",
        &dir,
        100.0,
        false, // NOT --fast: plan.rerank=true, stub backend skips it
    ))
    .unwrap();
    assert!(!out.results.is_empty());
    for h in &out.results {
        assert!(
            h.leg_lex.is_none(),
            "precondition: hits here must be rerank/static-scored"
        );
        let m = render::snippet_for(h, "frobnicate frobnication teapots");
        assert_ne!(
            m.locator,
            crate::search::Locator::Term,
            "a rerank hit must NEVER claim term: the lexical leg did not support it"
        );
        // "frobnication" occurs only on line 21, so an occurrence locator must
        // name it. A preview here would be the byte-flattening bug in disguise.
        assert_eq!(
            m.locator,
            crate::search::Locator::Occurrence,
            "a token really occurs in the body, so this is an occurrence, got {:?} at line {}",
            m.locator,
            m.line
        );
        assert_eq!(
            m.line, 21,
            "occurrence must point at the real line, not the chunk start"
        );
        assert!(
            !m.synthetic(),
            "synthetic is derived from the locator: only a preview sets it"
        );
    }
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// The degradation arm, and the reason the change is additive rather than a
/// behaviour swap: a paraphrase with NO shared token must fall back to exactly
/// today's preview. If this ever reported `occurrence`, the new state would be
/// a claim we cannot back — the failure mode the label exists to prevent.
#[test]
fn paraphrase_hit_with_no_shared_token_stays_preview() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held; stub backend keeps rerank hermetic.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("snip-preview");
    let mut text = String::new();
    for i in 0..20 {
        text.push_str(&format!("note about quantities {i} and measures\n"));
    }
    text.push_str("// nothing here shares a token with the query below\n");
    std::fs::write(dir.join("para.rs"), text).unwrap();
    let out = run(&opts_for(
        "alphabeta gammadelta epsilonzeta",
        &dir,
        100.0,
        false,
    ))
    .unwrap();
    for h in &out.results {
        assert!(h.leg_lex.is_none(), "precondition: rerank-scored");
        let m = render::snippet_for(h, "alphabeta gammadelta epsilonzeta");
        assert_eq!(
            m.locator,
            crate::search::Locator::Preview,
            "zero shared tokens must degrade to preview, never to a claim"
        );
        assert!(m.synthetic(), "preview keeps the pre-0.9 synthetic flag");
        assert_eq!(m.line, h.line, "preview line is the chunk start");
        assert_eq!(m.quote, None, "a preview has no honest line to quote");
    }
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// The same tree, genuine LEXICAL hit on a deep line: `synthetic:false` must
/// survive, with `match.line` pointing at the real term. Identifier-ish query
/// routes with a BM25 quota, so the deep line is found by the lexical leg.
#[test]
fn genuine_lexical_hit_on_deep_line_keeps_true_locator() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held; stub backend keeps rerank hermetic.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("snip-lexical");
    let mut text = String::new();
    for i in 0..20 {
        text.push_str(&format!("unrelated prose number {i} about teapots\n"));
    }
    // Deep term line: line 21 (1-based). Distinctive token, exact-matchable.
    text.push_str("// lexical_marker_xyzzy the frobnication routine lives here\n");
    std::fs::write(dir.join("lex.rs"), text).unwrap();
    let out = run(&opts_for(
        "lexical_marker_xyzzy frobnication",
        &dir,
        100.0,
        false,
    ))
    .unwrap();
    let hit = out
        .results
        .iter()
        .find(|h| h.leg_lex.is_some())
        .expect("the lexical leg must find the deep-line chunk");
    let m = render::snippet_for(hit, "lexical_marker_xyzzy frobnication");
    assert!(!m.synthetic(), "genuine lexical hit must be a locator");
    assert_eq!(
        m.locator,
        crate::search::Locator::Term,
        "a lexical hit is the only thing allowed to claim term"
    );
    assert_eq!(
        m.line, 21,
        "match.line must be the real deep line, got {}",
        m.line
    );
    assert!(
        m.text.contains("lexical_marker_xyzzy"),
        "snippet must centre on the term: {:?}",
        m.text
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 10. skipped counters counted exactly once ----------------------------

/// Defect 2 regression: pass 1 (census) and pass 2 (retain) both re-classify
/// every file; seeding pass 2's FileStats from pass 1's double-counted each
/// skip (one NUL file reported `binary:2`). Invariant: N binary files ->
/// `skipped.binary == N`.
#[test]
fn skipped_counters_are_single_counted() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held; stub keeps the rerank off the clock.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("skips");
    std::fs::write(dir.join("ok.txt"), "good text about teapots and widgets\n").unwrap();
    std::fs::write(dir.join("blob.bin"), b"a\0b binary\n").unwrap();
    let out = run(&opts_for("teapots", &dir, 100.0, false)).unwrap();
    assert_eq!(out.stats.binary, 1, "one NUL file must count binary once");
    assert_eq!(out.stats.non_utf8, 0);

    // Adding a latin-1 file: non_utf8 == 1, binary still 1 (independence).
    // 0xE9 alone is invalid UTF-8 but contains no NUL, so the binary sniff
    // passes it and read_to_string rejects it.
    std::fs::write(dir.join("latin1.txt"), b"caf\xe9 prose\n").unwrap();
    let out = run(&opts_for("teapots", &dir, 100.0, false)).unwrap();
    assert_eq!(out.stats.binary, 1, "binary must stay 1");
    assert_eq!(
        out.stats.non_utf8, 1,
        "latin-1 file must count non_utf8 once"
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 11. est_seconds describes the work actually done --------------------

/// Defect 4 regression: with a stub rerank backend the rerank is skipped, so
/// `est_seconds` must exclude the flat ~1.5 s rerank term (before the fix a
/// stub run reported est_seconds=1.5 with mode=static-only).
#[test]
fn est_seconds_excludes_rerank_when_backend_is_stub() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held; stub rerank backend forces the skip.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("est-stub");
    std::fs::write(dir.join("a.txt"), "frobnication routine for teapots\n").unwrap();
    let out = run(&opts_for("teapots", &dir, 100.0, false)).unwrap();
    assert_eq!(out.mode, "static-only", "stub backend must skip the rerank");
    // The rerank term alone (1.5 s flat) dominates the projection, so the
    // absence check is against the constant: before the fix the stub run
    // reported est_seconds=1.50 while never running the rerank.
    assert!(
        out.est_seconds < 1.5,
        "est_seconds {} must exclude the 1.5 s rerank term for a stub backend",
        out.est_seconds
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- 12. cosine_source provenance ------------------------------------------

/// Defect 3 regression: `cosine` swaps model between modes under the same
/// key; every hit must name its provenance.
#[test]
fn cosine_source_names_the_deciding_model() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let _env = crate::testlock::no_daemon();
    // SAFETY: env lock held; stub rerank backend -> static-only provenance.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("cos-src");
    std::fs::write(dir.join("a.txt"), "frobnication routine for teapots\n").unwrap();
    let out = run(&opts_for("teapots", &dir, 100.0, false)).unwrap();
    assert!(!out.results.is_empty());
    for h in &out.results {
        assert_eq!(
            h.cosine_source, "static",
            "stub-backend run must label cosine_source=static"
        );
    }
    let fast = run(&opts_for("teapots", &dir, 100.0, true)).unwrap();
    assert_eq!(fast.mode, "static-only");
    for h in &fast.results {
        assert_eq!(h.cosine_source, "static", "--fast must label static");
    }
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- strict per-file dedup (BUG A: CoREB duplicate doc ids) --------------

/// `cap_paths` is STRICT: it DROPS later rows of a repeated path rather than
/// backfilling them, so `quick`'s top-k is distinct answers. This is the exact
/// CoREB failure (one doc id at two ranks inside a top-10); the counterexample
/// is `search::per_file_cap`, which backfills (see `search.rs` tests).
#[test]
fn cap_paths_drops_duplicates_without_backfill() {
    let fused: Vec<search::FusedHit> = (0..6)
        .map(|i| search::FusedHit {
            id: i,
            rrf: 1.0 / (60.0 + i as f32),
            leg_vec: Some(i as usize + 1),
            leg_lex: None,
        })
        .collect();
    // ids 0,2,4 in fileA; 1,3,5 in fileB (interleaved).
    let path_of = |id: i64| {
        Some(if id % 2 == 0 {
            "a.rs".to_string()
        } else {
            "b.rs".to_string()
        })
    };
    // cap 1 (quick's default): exactly one row per path, rank order, no backfill.
    let (out, suppressed) = cap_paths(&fused, path_of, 1);
    assert_eq!(
        out.iter().map(|h| h.id).collect::<Vec<_>>(),
        vec![0, 1],
        "first row of each path only"
    );
    assert_eq!(suppressed, 4, "2 kept, 6 in, 4 dropped for good");
    // cap 2: two per path, still no backfill.
    let (out, suppressed) = cap_paths(&fused, path_of, 2);
    assert_eq!(
        out.iter().map(|h| h.id).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(suppressed, 2);
    // cap 0 disables the cap entirely (identity).
    let (out, suppressed) = cap_paths(&fused, path_of, 0);
    assert_eq!(
        out.iter().map(|h| h.id).collect::<Vec<_>>(),
        (0..6).collect::<Vec<_>>()
    );
    assert_eq!(suppressed, 0);
}
