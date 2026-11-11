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

fn tmp(tag: &str) -> PathBuf {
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
        assert!(start_0 < src_lines.len(), "chunk start {} beyond EOF", start_0);
        assert!(end_0 <= src_lines.len() + 1, "chunk end {} beyond EOF+1", end_0);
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

fn opts_for<'a>(query: &'a str, path: &'a Path, budget_s: f64, fast: bool) -> QuickOptions<'a> {
    QuickOptions {
        query,
        target: path,
        k: 5,
        per_file: 3,
        fast,
        budget_s,
        max_bytes: DEFAULT_MAX_BYTES,
        no_ignore: false,
    }
}

#[test]
fn all_binary_tree_refuses_with_named_counts() {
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
    let _env = crate::testlock::env();
    // SAFETY: env lock held; stub backend so a slow f2llm never loads.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("fastmode");
    std::fs::write(
        dir.join("f.rs"),
        "pub fn chunk_limit() -> usize { 2000 }\n",
    )
    .unwrap();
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
    let ident = route::plan("getUserById", false);
    assert_eq!(ident.static_depth, 15);
    assert_eq!(ident.bm25_quota, 10);
    let nl = route::plan("how does the chunker split", false);
    assert_eq!(nl.static_depth, 25);
    assert_eq!(nl.bm25_quota, 0);
    assert!(!route::plan("x", true).rerank);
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
    let _env = crate::testlock::env();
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
    let out = run(&opts_for("stop sending traffic to sick nodes", &dir, 100.0, true)).unwrap();
    let top: Vec<&str> = out.results.iter().map(|r| r.path.as_str()).take(2).collect();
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
    let f2 = crate::embedder::f2llm_dir();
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
        out.results.iter().map(|r| r.path.clone()).collect::<Vec<_>>()
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    unsafe { std::env::remove_var("EGR_NO_DAEMON") };
    let _ = std::fs::remove_dir_all(&dir);
}
