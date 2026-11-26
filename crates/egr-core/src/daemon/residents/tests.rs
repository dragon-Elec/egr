//! What a multi-model daemon must refuse, and how loudly.
//!
//! These are the P5 guarantees: residency is keyed on `(model_id, runtime)`,
//! and a runtime this build cannot run is a named refusal rather than a silent
//! fallback. Each test targets a branch that would otherwise be invisible
//! until someone got wrong vectors out of a daemon.

use super::*;

/// Presence-only skip for the identity tests, one shape with
/// `quick::potion::staged_or_skip`: `ready()` is `is_file()` checks
/// (`models/registry.rs`), so a staged-but-broken file still RUNS the test and
/// fails — "no weights on this checkout" and "weights that do not work" stay
/// distinguishable. Never a swallowed `identity` error.
fn require_weights(spec: &'static registry::ModelSpec) -> bool {
    if spec.ready(RuntimeKind::Ort) || spec.ready(RuntimeKind::Burn) {
        return true;
    }
    eprintln!(
        "skipped: {} artifacts absent at {} — stage {} or set EGR_REPO_ROOT to a checkout that has them",
        spec.name,
        spec.dir().display(),
        spec.default_dir
    );
    false
}

/// A burn request on a build without the GPU backend names the missing backend and
/// says what the daemon *can* do. The alternative — loading ort instead — would
/// hand the caller vectors from a different kernel under the runtime they asked
/// for, which is the cross-runtime contamination the socket split used to
/// prevent.
#[test]
fn burn_request_on_a_non_burn_build_names_the_feature() {
    // Only meaningful on a build that genuinely lacks the feature; the burn
    // build is expected to *succeed* here, so skip rather than lie.
    if crate::provider::supports(RuntimeKind::Burn) {
        eprintln!("skipping: this build links the GPU backend");
        return;
    }
    // A model that DOES declare burn support, so the failure is attributable
    // to the build and not to the model's runtime list.
    let spec: &'static registry::ModelSpec = registry::MODELS
        .iter()
        .find(|s| s.role == registry::Role::Embedder && s.runtimes.contains(&RuntimeKind::Burn))
        .expect("some embedder ships burn weights");
    if !require_weights(spec) {
        return;
    }
    let id = (spec.identity)(spec).expect("identity");
    // `ModelSpec` has no `Debug`, so `expect_err` cannot be used; the refusal
    // is the point and its text is what gets asserted.
    let err = match resolve_embedder(&id.0, RuntimeKind::Burn) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a burn request must not resolve on a non-burn build"),
    };
    assert!(err.contains("egr-gpu"), "must name the backend: {err}");
    assert!(
        err.contains("ort only"),
        "must say what this build can do: {err}"
    );
}

/// Asking a model for a runtime it does not ship is refused as a property of
/// the MODEL, not the build — the two failures need different fixes.
#[test]
fn a_runtime_the_model_does_not_ship_is_refused_by_name() {
    let spec = registry::MODELS
        .iter()
        .find(|s| s.role == registry::Role::Embedder && !s.runtimes.contains(&RuntimeKind::Burn))
        .expect("some embedder is ort-only");
    let id = (spec.identity)(spec).expect("identity");
    let err = match resolve_embedder(&id.0, RuntimeKind::Burn) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("an ort-only model must refuse burn"),
    };
    assert!(
        err.contains("does not support the burn runtime"),
        "must attribute it to the model: {err}"
    );
    assert!(
        err.contains("supported: ort"),
        "must list what it does support: {err}"
    );
}

/// An unknown `model_id` lists what the registry knows, so a client can tell a
/// typo from a model this build simply does not carry.
#[test]
fn an_unknown_model_id_lists_what_is_known() {
    let err = match resolve_embedder("no-such-model:aa:bb", RuntimeKind::Ort) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("an unknown id must be refused"),
    };
    assert!(err.contains("no embedder"), "{err}");
    assert!(err.contains("known:"), "must name the alternatives: {err}");
}

/// A judge's id resolves through the SCORER table only. This is the separation
/// that keeps a score from ever entering `vectors.bin`: an embedder id must not
/// resolve as a scorer, even though both are models in one registry.
#[test]
fn a_scorer_id_does_not_resolve_as_an_embedder() {
    let judge = registry::MODELS
        .iter()
        .find(|s| s.role == registry::Role::Judge)
        .expect("a judge is registered");
    if !require_weights(judge) {
        return;
    }
    let id = (judge.identity)(judge).expect("identity");
    let err = match resolve_embedder(&id.0, RuntimeKind::Ort) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a judge must not be openable as an embedder"),
    };
    assert!(err.contains("no embedder"), "{err}");
}

/// Two runtimes of the same model are two residents, not one. This is the
/// property that replaced the per-runtime socket name: with one socket, the
/// KEY is what keeps ort and burn vectors apart.
#[test]
fn residency_keys_on_model_and_runtime() {
    let mut r = Residents::new();
    // Insert two stub residents under the same model id but different runtimes
    // and confirm both survive — a `HashMap<String, _>` would have collapsed
    // them into one.
    r.embedders.insert(
        ("m:aa:bb".into(), RuntimeKind::Ort),
        Resident {
            model: Box::new(crate::embedder::StubEmbedder::new(8)),
            last_used: Instant::now(),
            label: "stub".into(),
            role: "embedder",
        },
    );
    r.embedders.insert(
        ("m:aa:bb".into(), RuntimeKind::Burn),
        Resident {
            model: Box::new(crate::embedder::StubEmbedder::new(8)),
            last_used: Instant::now(),
            label: "stub".into(),
            role: "embedder",
        },
    );
    assert_eq!(r.embedders.len(), 2, "two runtimes are two residents");
    let described = r.describe();
    let runtimes: Vec<&str> = described.iter().map(|d| d.runtime).collect();
    assert!(runtimes.contains(&"ort"), "{described:?}");
    assert!(runtimes.contains(&"burn"), "{described:?}");
}

/// Idle eviction is per model, so a quiet judge does not take a busy embedder
/// with it. `idle = 0` disables eviction entirely (the documented meaning of
/// `--idle 0`).
#[test]
fn eviction_is_per_resident_and_zero_disables_it() {
    let mut r = Residents::new();
    r.embedders.insert(
        ("busy".into(), RuntimeKind::Ort),
        Resident {
            model: Box::new(crate::embedder::StubEmbedder::new(8)),
            last_used: Instant::now(),
            label: "busy".into(),
            role: "embedder",
        },
    );
    r.scorers.insert(
        ("quiet".into(), RuntimeKind::Ort),
        Resident {
            model: Box::new(StubScorer),
            last_used: Instant::now() - Duration::from_secs(600),
            label: "quiet".into(),
            role: "scorer",
        },
    );

    // Zero means "never evict", so the stale one survives.
    assert!(r.evict_idle(Duration::ZERO).is_empty());
    assert_eq!(r.scorers.len(), 1);

    // A one-minute window drops the ten-minute-idle scorer and keeps the
    // embedder that was just used.
    let dropped = r.evict_idle(Duration::from_secs(60));
    assert_eq!(dropped, vec!["scorer quiet".to_string()]);
    assert_eq!(r.embedders.len(), 1, "the busy embedder must survive");
    assert!(r.scorers.is_empty());
}

/// A scorer that always returns zero, for the eviction test above. Scoring is
/// not under test there — only the table's bookkeeping.
struct StubScorer;

impl Scorer for StubScorer {
    fn name(&self) -> &str {
        "stub-scorer"
    }
    fn source(&self) -> &'static str {
        "rerank"
    }
    fn score(&mut self, pairs: &[crate::judge::Pair<'_>]) -> Result<Vec<f32>> {
        Ok(vec![0.0; pairs.len()])
    }
}

/// A permanent refusal must not promise a fallback and must name the fix.
///
/// The shipped envelope said "the client falls back in-process" for a MISSING
/// CARGO FEATURE — where in-process fails identically — and paired it with
/// "retry; if it keeps failing, pass --no-daemon". Both were false, and both
/// violate constraint 10 (a hint must be actionable). This pins the corrected
/// shape.
#[test]
fn a_permanent_refusal_is_not_advertised_as_recoverable() {
    if crate::provider::supports(RuntimeKind::Burn) {
        eprintln!("skipping: this build links the GPU backend");
        return;
    }
    let spec = registry::MODELS
        .iter()
        .find(|s| s.role == registry::Role::Embedder && s.runtimes.contains(&RuntimeKind::Burn))
        .expect("some embedder ships burn weights");
    if !require_weights(spec) {
        return;
    }
    let id = (spec.identity)(spec).expect("identity");
    let err = match resolve_embedder(&id.0, RuntimeKind::Burn) {
        Err(e) => e,
        Ok(_) => panic!("a burn request must be refused on a non-burn build"),
    };

    // It is classified permanent, so the dispatcher takes the no-fallback arm.
    assert!(!is_transient(&err), "a missing feature is permanent");

    // The message does not claim a fallback that cannot happen.
    let msg = format!("{err:#}");
    assert!(
        !msg.to_ascii_lowercase().contains("falls back"),
        "a permanent refusal must not promise a fallback: {msg}"
    );

    // And the hint tells the caller what to DO.
    let hint = permanent_hint(&err).expect("a permanent refusal carries its own hint");
    assert!(
        hint.contains("egr-gpu"),
        "the hint must name the rebuild: {hint}"
    );
}

/// A model that does not ship a runtime points at the runtimes it does ship.
#[test]
fn an_unsupported_runtime_hint_names_the_supported_ones() {
    let spec = registry::MODELS
        .iter()
        .find(|s| s.role == registry::Role::Embedder && !s.runtimes.contains(&RuntimeKind::Burn))
        .expect("some embedder is ort-only");
    let id = (spec.identity)(spec).expect("identity");
    let err = match resolve_embedder(&id.0, RuntimeKind::Burn) {
        Err(e) => e,
        Ok(_) => panic!("ort-only model must refuse burn"),
    };
    assert!(!is_transient(&err));
    let hint = permanent_hint(&err).expect("hint");
    assert!(
        hint.contains("ort"),
        "hint must name a runtime that works: {hint}"
    );
}
