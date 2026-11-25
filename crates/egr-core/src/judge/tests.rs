//! Tests for the judge seam: the parts that must hold WITHOUT the artifacts,
//! plus gated end-to-end checks that skip when hs1 is not staged.
//!
//! The non-negotiable invariant is the ROLE separation: a cross-encoder is not
//! an embedder, and nothing may let it become the index model. Those tests run
//! everywhere; the ones that need 195 MB of weights say so and skip.

use super::*;

/// `Choice` parsing refuses junk instead of defaulting: `--judge hs-1` (a
/// plausible typo) must not silently run whichever judge happens to be the
/// default — that is how a benchmarking afternoon gets mislabelled.
#[test]
fn judge_choice_parses_exactly_and_refuses_junk() {
    assert_eq!(Choice::parse("hs1"), Some(Choice::Hs1));
    assert_eq!(Choice::parse(" HS-RERANK-1 "), Some(Choice::Hs1));
    assert_eq!(Choice::parse("rerank"), Some(Choice::Hs1));
    assert_eq!(Choice::parse("embedder"), Some(Choice::Embedder));
    assert_eq!(Choice::parse("F2LLM"), Some(Choice::Embedder));
    assert_eq!(Choice::parse("gemma"), Some(Choice::Embedder));
    assert_eq!(Choice::parse("hs-1"), None, "a typo is not a judge");
    assert_eq!(Choice::parse(""), None);
    assert_eq!(Choice::parse("cross-encoder"), None);
    assert_eq!(Choice::DEFAULT, Choice::Hs1);
}

/// The default must be the measured-better arm, and flipping it must be a
/// visible edit here — the numbers in the doc comment are the reason.
#[test]
fn default_is_the_cross_encoder() {
    assert_eq!(Choice::DEFAULT.as_str(), "hs1");
    assert_eq!(Choice::Embedder.as_str(), "embedder");
}

/// `EGR_JUDGE` junk is an ERROR naming both arms, not a fallback: the env is
/// the probe harness's surface, and a typo there silently changing the judge
/// would make every measurement after it unattributable.
#[test]
fn env_junk_is_a_named_error() {
    let _env = crate::testlock::env();
    unsafe { std::env::set_var("EGR_JUDGE", "hs1 ") };
    assert_eq!(Choice::from_env().unwrap(), Choice::Hs1);
    unsafe { std::env::set_var("EGR_JUDGE", "crossenc") };
    let msg = format!("{:#}", Choice::from_env().unwrap_err());
    assert!(msg.contains("hs1"), "must name the valid value: {msg}");
    assert!(msg.contains("embedder"), "must name the rollback: {msg}");
    unsafe { std::env::remove_var("EGR_JUDGE") };
    assert_eq!(Choice::from_env().unwrap(), Choice::DEFAULT);
}

/// THE invariant: the registry refuses to let hs1 be an embedder, and the
/// name lookup used by `EGR_EMBEDDER` cannot see it.
///
/// A cross-encoder emits no vector, so "it became the index embedder" would
/// not even produce wrong vectors — it would replace `model_id` and
/// invalidate every existing index. Both the role filter and the loud
/// constructor refusal are asserted because either alone is one edit away
/// from being removed.
#[test]
fn a_judge_can_never_be_selected_as_the_embedder() {
    let spec = crate::models::registry::judge_spec();
    assert_eq!(spec.role, crate::models::registry::Role::Judge);
    assert!(
        !spec.auto_detect,
        "auto-detection answers 'what fills the index'"
    );
    assert!(
        crate::models::registry::embedder_by_cli_name("hs1").is_none(),
        "EGR_EMBEDDER=hs1 must be refused, not routed to a cross-encoder"
    );
    assert!(
        !crate::models::registry::embedder_cli_names().contains("hs1"),
        "the --embedder affordance must not offer a judge: {}",
        crate::models::registry::embedder_cli_names()
    );
    // And the constructor itself refuses with a sentence that names the fix.
    let err = crate::infer::open_model(spec, RuntimeKind::Ort)
        .err()
        .expect("a judge must not open as an embedder");
    let msg = format!("{err:#}");
    assert!(msg.contains("cross-encoder"), "{msg}");
    assert!(
        msg.contains("--judge hs1"),
        "must name the right flag: {msg}"
    );
}

/// The judge's identity is its own: it must never collide with f2llm's, and it
/// must not be mistaken for a vector model (dim 0). Gated on the artifacts —
/// identity hashes them, so there is nothing to test without them.
#[test]
fn judge_identity_is_distinct_and_vectorless() {
    let spec = crate::models::registry::judge_spec();
    if !spec.ready(RuntimeKind::Ort) {
        eprintln!("skipped: hs1 artifacts absent at {}", spec.dir().display());
        return;
    }
    let (id, dim) = (spec.identity)(spec).expect("hs1 identity");
    assert!(id.starts_with("hs-rerank-1:"), "shape changed: {id}");
    assert_eq!(dim, 0, "a judge has no vector width");
    assert_eq!(
        id.matches(':').count(),
        2,
        "identity must pin graph:tokenizer: {id}"
    );
    // The registry already asserts this for embedders; restated here because
    // a judge sharing a prefix with f2llm would make `ceremony::from_model_id`
    // decorate judge pairs with f2llm's template.
    assert!(!id.starts_with("f2llm"), "{id}");
    assert!(matches!(
        crate::ceremony::Kind::from_model_id(&id),
        crate::ceremony::Kind::Judge
    ));
}

/// The pair ceremony carries NO prefixes — the tokenizer's template inserts
/// the separators, so anything prepended here would be scored as content.
/// This is the whole of hs1's ceremony, so a regression here is a silent
/// quality loss with no error anywhere.
#[test]
fn pair_ceremony_is_raw_on_both_sides() {
    let (q, d) = ceremony::pair(
        crate::ceremony::Kind::Judge,
        "how do we know the rollout finished",
        "/x/k8s.yaml",
        "kubectl rollout status deployment/app",
    );
    assert_eq!(q, "how do we know the rollout finished");
    assert_eq!(d, "kubectl rollout status deployment/app");
    // No prefix of any kind, and no separator tokens added by hand.
    for s in [q, d] {
        assert!(!s.starts_with("query:"), "no query prefix: {s}");
        assert!(!s.starts_with("title:"), "no title prefix: {s}");
        assert!(!s.contains("<bos>") && !s.contains("<eos>"), "{s}");
    }
}

/// The judge ceremony must NOT be a digest input: it embeds nothing, so a
/// change to it cannot make an index stale. Asking for a digest OF a judge is
/// a routing bug, so it asserts rather than returning a number.
#[test]
#[should_panic(expected = "neither a cross-encoder nor a static filter persists text")]
fn document_digest_refuses_a_judge() {
    let _ = ceremony::document_digest(crate::ceremony::Kind::Judge);
}

/// The scoring seam must return one score per pair IN THE CALLER'S ORDER,
/// even when the bucketing reorders rows by length. A scorer is useless if its
/// k-th score belongs to someone else's pair, and the failure is silent.
#[test]
fn score_all_restores_pair_order() {
    struct Fake {
        seen: Vec<(usize, usize)>,
    }
    impl crate::infer::LoadedScorer for Fake {
        fn kind(&self) -> RuntimeKind {
            RuntimeKind::Ort
        }
        fn score(
            &mut self,
            encodings: &[tokenizers::Encoding],
        ) -> Result<crate::infer::ScoredOutput> {
            let max_len = encodings
                .iter()
                .map(|e| e.get_ids().len())
                .max()
                .unwrap_or(0);
            self.seen.push((encodings.len(), max_len));
            // The score IS the token count: verifiable against the pair.
            Ok(crate::infer::ScoredOutput {
                scores: encodings.iter().map(|e| e.get_ids().len() as f32).collect(),
            })
        }
    }

    let spec = crate::models::registry::judge_spec();
    let tok_path = spec.tokenizer_path(&spec.dir());
    if !tok_path.is_file() {
        eprintln!("skipped: hs1 tokenizer absent at {}", tok_path.display());
        return;
    }
    let tok = tokenizers::Tokenizer::from_file(&tok_path).expect("hs1 tokenizer");
    let pairs: Vec<(String, String)> = vec![
        ("alpha".into(), "one two".into()),
        (
            "beta".into(),
            "a considerably longer document with many more tokens in it".into(),
        ),
        ("gamma".into(), "three".into()),
    ];
    let mut m = Fake { seen: Vec::new() };
    let (scores, cut) = crate::infer::score_all(&mut m, &tok, &pairs, 1, 8192).expect("score");
    assert_eq!(scores.len(), pairs.len());
    assert_eq!(cut.count, 0);
    // Each pair's score is its OWN tokenized length, with the template the
    // tokenizer inserts — so compare against the tokenizer, not a guess.
    for (i, (q, d)) in pairs.iter().enumerate() {
        let want = tok
            .encode((q.as_str(), d.as_str()), true)
            .expect("encode pair")
            .get_ids()
            .len() as f32;
        assert_eq!(
            scores[i], want,
            "pair {i} got another pair's score — the order was not restored"
        );
    }
    // A tight budget must really split, or this test proves nothing about
    // reordering.
    assert!(
        m.seen.len() > 1,
        "tight budget produced one slice: {:?}",
        m.seen
    );
}

/// hs1 end-to-end: the smoke test from the brief, asserted. A rollout query
/// must outrank a risotto recipe by a wide margin. Gated on the artifacts.
#[test]
#[ignore = "requires hs1 artifacts (195 MB) + real inference"]
fn hs1_scores_a_pair_about_deployment_above_a_recipe() {
    let _env = crate::testlock::env();
    unsafe { std::env::set_var("EGR_JUDGE", "hs1") };
    unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
    let mut j = open(Choice::Hs1).expect("open hs1");
    assert_eq!(j.source(), "rerank");
    let pairs = vec![
        Pair {
            query: "after uploading, how do we know the change took effect",
            path: "/x/k8s.yaml",
            body: "kubectl rollout status deployment/app --timeout=120s",
        },
        Pair {
            query: "after uploading, how do we know the change took effect",
            path: "/x/docker.txt",
            body: "docker build -t app . && docker push registry/app",
        },
        Pair {
            query: "after uploading, how do we know the change took effect",
            path: "/x/recipe.txt",
            body: "a recipe for mushroom risotto with parmesan",
        },
    ];
    let s = j.score(&pairs).expect("score");
    assert_eq!(s.len(), 3);
    assert!(
        s[0] > s[1] && s[1] > s[2],
        "expected rollout > build > recipe, got {s:?}"
    );
    // A logit, not a probability: proving we do NOT squash. A sigmoid would
    // put every value in (0,1); these are comfortably negative.
    assert!(
        s.iter().all(|v| *v < 0.0),
        "raw logits should be negative here (a sigmoid leaked in?): {s:?}"
    );
    unsafe { std::env::remove_var("EGR_JUDGE") };
    unsafe { std::env::remove_var("EGR_NO_DAEMON") };
}

/// The rollback arm must produce a cosine, on the same pairs, without the hs1
/// artifacts — and it must be labelled differently, so two runs with different
/// judges can never be compared as if `cosine` meant one thing.
#[test]
fn the_embedder_rollback_is_labelled_differently() {
    let _env = crate::testlock::env();
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
    let mut j = open(Choice::Embedder).expect("open the rollback judge");
    assert_eq!(j.source(), "rerank_cosine");
    assert!(
        !j.semantic(),
        "the stub has no semantics; quick must skip it"
    );
    let pairs = vec![Pair {
        query: "teapots",
        path: "/x/a.txt",
        body: "teapots",
    }];
    let s = j.score(&pairs).expect("score");
    assert_eq!(s.len(), 1);
    assert!(s[0].is_finite());
    unsafe { std::env::remove_var("EGR_NO_DAEMON") };
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
}
