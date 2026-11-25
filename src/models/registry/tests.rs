//! Registry invariants. Split out of `registry.rs` at the 35 KB cap (pure move
//! plus the `Role::Static` assertions). Checked here rather than in a command
//! test because this is where a new model would break them: the registry is the
//! single constructor path, so its invariants ARE the contract.

use super::*;
use crate::infer::RuntimeKind;

#[test]
fn registry_invariants_hold() {
    // The stub is present, is last, and is not auto-detected.
    let stub = stub_spec();
    assert_eq!(stub.cli_name, "stub");
    assert!(!stub.auto_detect, "the stub is a fallback, not a detection");
    assert_eq!(MODELS.last().map(|s| s.cli_name), Some("stub"));

    // Names are unique and non-empty — a duplicate would make `--embedder`
    // ambiguous, and `cli_names()` is an error message.
    let mut names: Vec<&str> = MODELS.iter().map(|s| s.cli_name).collect();
    names.sort_unstable();
    let before = names.len();
    names.dedup();
    assert_eq!(before, names.len(), "duplicate cli_name in the registry");
    assert!(MODELS.iter().all(|s| !s.cli_name.is_empty()));

    // Every auto-detectable model must ship a tokenizer and at least one
    // runtime weight, or `ready()` would claim it and `open` would fail
    // after the status line already said it was chosen.
    for spec in MODELS.iter().filter(|s| s.auto_detect) {
        assert!(!spec.tokenizer.is_empty(), "{}: no tokenizer", spec.name);
        assert!(!spec.weights.is_empty(), "{}: no weights", spec.name);
        assert!(!spec.runtimes.is_empty(), "{}: no runtimes", spec.name);
        for (rt, _) in spec.weights {
            assert!(
                spec.runtimes.contains(rt),
                "{} ships weights for a runtime it does not support: {}",
                spec.name,
                rt.as_str()
            );
        }
    }

    // f2llm supports both runtimes and pins its identity anchor under BOTH —
    // that is what keeps `model_id` runtime-independent.
    let f2 = by_cli_name("f2llm").expect("f2llm entry");
    assert!(f2.runtimes.contains(&RuntimeKind::Ort));
    assert!(f2.runtimes.contains(&RuntimeKind::Burn));
    assert!(f2.always_required.contains(&"model_int8.onnx"));
    assert_eq!(f2.dim, 320);

    // gemma claims BOTH runtimes: ort's q8 graph (the shipped baseline) and
    // burn's bf16 safetensors port. Both must ship their own weight file and
    // the boarding anchor must be runtime-free, or `pick`/`ready` would
    // advertise a runtime whose weights are absent.
    let gemma = by_cli_name("gemma").expect("gemma entry");
    assert!(gemma.runtimes.contains(&RuntimeKind::Ort));
    assert!(gemma.runtimes.contains(&RuntimeKind::Burn));
    assert_eq!(
        gemma.pooling,
        crate::infer::Pooling::Mean,
        "gemma's burn arm pools in Rust; the registry must state the operation"
    );
    assert!(
        gemma
            .weights_for(std::path::Path::new("/x"), RuntimeKind::Burn)
            .is_some_and(|p| p.ends_with("model.safetensors")),
        "gemma must name its burn weight file"
    );
    // The identity anchor is the ONNX blob, which is what keeps `model_id`
    // (and therefore the swap gate) identical across a runtime switch.
    assert!(gemma.always_required.contains(&"model_quantized.onnx"));

    // Every identity fn must be callable without loading a model: the stub
    // always answers, which is the property `remote::identity` relies on.
    let (id, dim) = (stub.identity)(stub).expect("stub identity is infallible");
    assert_eq!(id, format!("stub-{dim}"));
}

#[test]
fn burn_knob_parsers_are_explicit() {
    #[cfg(feature = "burn-rt")]
    {
        use crate::infer::gemma2_rt::GqaMode;
        assert_eq!(GqaMode::parse("expand"), Some(GqaMode::Expand));
        assert_eq!(GqaMode::parse(" Grouped "), Some(GqaMode::Grouped));
        assert_eq!(GqaMode::parse("fused"), None);
        assert_eq!(GqaMode::parse(""), None);
    }
}

/// `--embedder <typo>` must fail naming every valid value, not just the first:
/// the message is the whole affordance. Every EMBEDDER, that is — a judge and a
/// static filter are deliberately absent, because offering either as an
/// `--embedder` value would invite the one swap this registry refuses.
#[test]
fn cli_names_covers_every_embedder_and_nothing_else() {
    let names = cli_names();
    for spec in MODELS.iter().filter(|s| s.role == Role::Embedder) {
        assert!(
            names.contains(spec.cli_name),
            "cli_names() omits {}: {names}",
            spec.cli_name
        );
    }
    for spec in MODELS
        .iter()
        .filter(|s| s.role != Role::Embedder)
    {
        assert!(
            !names.contains(spec.cli_name),
            "cli_names() must not offer {} (role {:?}): {names}",
            spec.cli_name,
            spec.role
        );
        assert!(
            embedder_by_cli_name(spec.cli_name).is_none(),
            "a non-embedder must not resolve through the embedder lookup"
        );
    }
    assert!(by_cli_name("nope").is_none());
}

/// Role invariants: an embedder declares a width and an embed constructor; a
/// judge declares neither a width nor an embedder constructor and does declare
/// a scorer; a static filter declares a width, NO scorer, and is never detected.
/// These are the registry-side half of "nothing but an embedder fills the index".
#[test]
fn roles_are_structurally_separated() {
    for spec in MODELS {
        match spec.role {
            Role::Embedder => {
                assert!(spec.dim > 0, "{}: an embedder needs a width", spec.name);
                assert!(
                    spec.open_scorer.is_none(),
                    "{}: an embedder must not claim a scorer",
                    spec.name
                );
            }
            Role::Judge => {
                assert!(
                    !spec.auto_detect,
                    "{}: a judge is never detected",
                    spec.name
                );
                assert!(spec.dim == 0, "{}: a judge has no width", spec.name);
                assert!(
                    spec.open_scorer.is_some(),
                    "{}: a judge needs a scorer constructor",
                    spec.name
                );
            }
            Role::Static => {
                assert!(
                    !spec.auto_detect,
                    "{}: a static filter is never detected — detection answers \
                     `what fills the index`",
                    spec.name
                );
                assert!(
                    spec.dim > 0,
                    "{}: a static filter still emits a vector width",
                    spec.name
                );
                assert!(
                    spec.open_scorer.is_none(),
                    "{}: a static filter is not a pair scorer",
                    spec.name
                );
            }
        }
    }
    let hs1 = judge_spec();
    assert_eq!(hs1.role, Role::Judge);
    assert_eq!(hs1.ceremony, crate::ceremony::Kind::Judge);
    assert_eq!(
        hs1.pooling,
        crate::infer::Pooling::GraphScalar,
        "a cross-encoder's graph emits the scalar; the runtime pools nothing"
    );
    // The external-data blob is part of the artifact, not an optional
    // extra: ORT resolves it relative to the graph.
    assert!(hs1.always_required.contains(&"model.onnx.data"));
    assert!(
        !hs1.always_required.contains(&"model_int8.onnx"),
        "hs1 is not the index model and must not name its anchor"
    );
}

/// The static filter's ONE contract: it can be held and served, and it can
/// never be selected as the model that writes `vectors.bin`.
#[test]
fn static_is_never_selectable_as_the_index_embedder() {
    let potion = by_cli_name("potion").expect("potion entry");
    assert_eq!(potion.role, Role::Static);
    assert_eq!(potion.dim, 256);
    assert_eq!(potion.ceremony, crate::ceremony::Kind::Static);
    assert_eq!(
        potion.pooling,
        crate::infer::Pooling::GraphVector,
        "the graph pools and normalises; a second pool would change the meaning"
    );
    assert!(
        !potion.ceremony.is_embedder(),
        "a Static ceremony must not key an index digest (SPEC §2.7)"
    );
    // The two selection paths, both refused.
    assert!(embedder_by_cli_name("potion").is_none());
    assert!(
        MODELS
            .iter()
            .filter(|s| s.role == Role::Embedder && s.auto_detect)
            .all(|s| s.cli_name != "potion"),
        "auto-detection must never hand back the static filter"
    );
    assert!(
        !cli_names().contains("potion"),
        "the `--embedder` affordance must not offer it"
    );
}

/// `EGR_EMBEDDER=potion` through the ONE identity reader every command uses:
/// a loud error naming the valid embedders, never a socket named after it.
#[test]
fn egr_embedder_potion_is_refused_by_name() {
    let _env = crate::testlock::env();
    // SAFETY: the env lock above serializes every test that reads this.
    unsafe { std::env::set_var("EGR_EMBEDDER", "potion") };
    let err = crate::infer::identity().expect_err("EGR_EMBEDDER=potion must be refused");
    let msg = format!("{err:#}");
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    assert!(
        msg.contains("EGR_EMBEDDER must be one of"),
        "the refusal must name the valid set: {msg}"
    );
    for valid in ["f2llm", "gemma"] {
        assert!(msg.contains(valid), "the refusal omits {valid}: {msg}");
    }
    assert!(
        !msg.contains("potion,"),
        "potion must not be offered as a valid embedder: {msg}"
    );
}

/// The runtime parser refuses junk instead of defaulting, and accepts the
/// documented spellings.
#[test]
fn runtime_parser_is_explicit() {
    assert_eq!(RuntimeKind::parse_public("ORT"), Some(RuntimeKind::Ort));
    assert_eq!(RuntimeKind::parse_public(" burn "), Some(RuntimeKind::Burn));
    assert_eq!(RuntimeKind::parse_public("cuda"), None);
    assert_eq!(RuntimeKind::parse_public(""), None);
}

/// Asking for burn must never be a silent fallback: on a build without the
/// feature it is an error whose text names the build flag (constraints 6
/// and 10).
#[test]
fn burn_request_names_the_build_feature_when_absent() {
    let res = crate::infer::runtime(RuntimeKind::Burn);
    if cfg!(feature = "burn-rt") {
        assert!(
            res.is_ok(),
            "a feature build must construct the burn runtime"
        );
        assert_eq!(res.unwrap().kind(), RuntimeKind::Burn);
    } else {
        let err = res.err().expect("a default build must refuse burn");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("burn-rt"),
            "the refusal must name the build feature: {msg}"
        );
    }
}
