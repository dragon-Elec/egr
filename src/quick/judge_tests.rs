//! Judge-side tests for `egr quick`: the model that decides stage 2's ORDER.
//!
//! Split out of `quick/tests.rs` (35 KB cap) and kept as its own file for a
//! reason beyond size: these tests assert *which model ranked the results*,
//! which is a different claim from everything in `tests.rs` (shape, guards,
//! rendering). A judge change should show up here and nowhere else.

use super::tests::{opts_for, tmp};
use super::*;

// ---- 11b. the judge is named, and the default is hs1 ----------------------

/// The default judge is hs1 and the run must SAY so: `mode` alone cannot
/// distinguish a cross-encoder logit from an f2llm cosine, and a silent judge
/// swap is exactly the "relevance delta that was really a model swap" failure
/// `cosine_source` exists to prevent.
#[test]
fn quick_names_the_cross_encoder_judge_in_its_output() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let hs = crate::models::registry::judge_spec();
    if !hs.ready(crate::infer::RuntimeKind::Ort) {
        eprintln!("skipped: hs1 artifacts absent at {}", hs.dir().display());
        return;
    }
    let _env = crate::testlock::env();
    // SAFETY: env lock held. No daemon: the judge is in-process by design.
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
    let dir = tmp("judge-hs1");
    std::fs::write(
        dir.join("probe_gate.rs"),
        "// readiness gate for container fleet\n\
         pub fn hold_back_failing(pod: &Pod) -> bool {\n\
             !pod.probe_succeeded\n\
         }\n",
    )
    .unwrap();
    std::fs::write(dir.join("recipe.txt"), "a recipe for mushroom risotto\n").unwrap();
    let mut opts = opts_for(
        "what keeps ailing pods from being sent traffic until they answer",
        &dir,
        100.0,
        false,
    );
    opts.judge = crate::judge::Choice::Hs1;
    opts.judge_explicit = true;
    let out = run(&opts).unwrap();
    assert_eq!(out.mode, "static+rerank", "the judge must have run");
    let judge = out.judge.as_deref().expect("the judge must be named");
    assert!(
        judge.starts_with("hs-rerank-1:"),
        "judge must be the hs1 identity, got {judge}"
    );
    // A logit, not a cosine — the provenance name must say which.
    for h in &out.results {
        assert_eq!(
            h.cosine_source, "rerank",
            "an hs1-scored hit must not claim a cosine provenance"
        );
    }
    // ... and it must reach the JSON, not only the struct.
    let json = render::render_json(&out, opts.query, 5, crate::commands::Detail::Paths);
    assert!(json.contains("\"judge\":\"hs-rerank-1:"), "{json}");
    assert!(json.contains("\"cosine_source\":\"rerank\""), "{json}");
    unsafe { std::env::remove_var("EGR_NO_DAEMON") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// The rollback: `--judge embedder` scores with the configured embedder's
/// cosine and labels it `rerank_cosine`. The label is the whole point — the
/// number is not comparable with an hs1 logit, so it must not answer to the
/// same `cosine_source`.
#[test]
fn the_rollback_judge_labels_a_cosine() {
    if !potion::potion_dir().join("model_int8.onnx").is_file() {
        eprintln!("skipped: potion artifact absent");
        return;
    }
    let f2 = crate::models::registry::by_cli_name("f2llm").expect("f2llm");
    if !f2.ready(crate::infer::RuntimeKind::Ort) {
        eprintln!("skipped: f2llm artifacts absent");
        return;
    }
    let _env = crate::testlock::env();
    // SAFETY: env lock held; hermetic in-process run with the real embedder.
    unsafe { std::env::set_var("EGR_EMBEDDER", "f2llm") };
    unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
    let dir = tmp("judge-rollback");
    std::fs::write(
        dir.join("a.rs"),
        "// frobnicate the teapot before serving\npub fn serve(t: &Teapot) {}\n",
    )
    .unwrap();
    std::fs::write(dir.join("b.txt"), "an unrelated note about gardening\n").unwrap();
    let mut opts = opts_for("how do we frobnicate the teapot", &dir, 100.0, false);
    opts.judge = crate::judge::Choice::Embedder;
    opts.judge_explicit = true;
    let out = run(&opts).unwrap();
    assert_eq!(out.mode, "static+rerank");
    assert!(
        out.judge
            .as_deref()
            .is_some_and(|j| j.starts_with("f2llm-80m-q8:")),
        "the rollback judge must name the embedder: {:?}",
        out.judge
    );
    for h in &out.results {
        assert_eq!(
            h.cosine_source, "rerank_cosine",
            "a cosine must not be labelled like a logit"
        );
    }
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    unsafe { std::env::remove_var("EGR_NO_DAEMON") };
    let _ = std::fs::remove_dir_all(&dir);
}
