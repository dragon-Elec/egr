//! The MODEL REGISTRY: one entry per model, no dispatch chains.
//!
//! Adding a model is one entry in [`MODELS`] plus its constructor — nothing
//! else in the crate learns its name. Adding a RUNTIME is one
//! [`crate::infer::InferenceRuntime`] impl; every model that lists it in
//! `runtimes` gets it. The two axes are independent on purpose (see
//! `src/infer/mod.rs`).
//!
//! Each entry carries the five things that used to be scattered across
//! `embedder.rs`, `f2llm.rs`, `remote/lifecycle.rs` and `limits.rs`:
//!   1. **artifacts** — dir (env + default), tokenizer name, and the weight
//!      file *per runtime*, because ort loads ONNX while burn loads
//!      safetensors;
//!   2. **identity** — how `model_id` is derived. This is the swap gate's input
//!      and it is deliberately RUNTIME-INDEPENDENT: it hashes the canonical
//!      weights blob + the tokenizer, never the runtime's own copy of the
//!      weights. Swapping ort→burn on an existing index therefore does NOT
//!      re-index (same weights, same ceremony ⇒ same identity). ADR-001 §8
//!      gates the numerics; the swap gate is not the place to re-litigate them,
//!      and a runtime in the hash would silently invalidate every index the day
//!      a second runtime is enabled.
//!   3. **dim**, **ceremony kind**, **pooling** — what the caller validates and
//!      what the input text must be decorated as. Ceremony itself still has
//!      exactly one definition (`ceremony.rs`); the registry only names which
//!      `Kind` an entry uses.
//!   4. **runtimes** — an explicit support list, so asking for an unsupported
//!      pair fails naming both sides instead of loading something wrong.
//!
//! One known wart, documented rather than hidden: `config::Backend` (the
//! config-file vocabulary, with `profile` expansion) is a closed enum, so a new
//! model needs one arm there too. That is a file-tier parsing table, not a
//! dispatch chain — the embedder, daemon, search and index paths all go through
//! this registry and never mention a model by name.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::ceremony::Kind;
use crate::embedder::{Embedder, GemmaEmbedder, LoadTimings, STUB_DIM};
use crate::infer::{GraphInputs, Pooling, RuntimeKind};
use crate::judge::Scorer;

/// Builds the model's embedder for one runtime.
pub type OpenFn = fn(&'static ModelSpec, RuntimeKind) -> Result<(Box<dyn Embedder>, LoadTimings)>;
/// Builds the model's PAIR SCORER for one runtime (judges only).
pub type OpenScorerFn =
    fn(&'static ModelSpec, RuntimeKind) -> Result<(Box<dyn Scorer>, LoadTimings)>;

/// What a model is FOR. The distinction is load-bearing, not documentation:
/// an embedder fills `vectors.bin` and its identity is the swap gate, while a
/// judge ranks candidates and persists nothing. hs1 is a cross-encoder — it
/// emits no vector at all — so letting it into the embedder path would
/// invalidate every existing index (its `model_id` would replace f2llm's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Produces embedding vectors: `index`, `search`, the daemon.
    Embedder,
    /// Produces one relevance score per `(query, document)` pair: `quick`'s
    /// rerank. NEVER auto-detected and never accepted by `EGR_EMBEDDER`.
    Judge,
}
/// Derives `(model_id, dim)` WITHOUT loading a model — the daemon client needs
/// this to name a socket and open a store.
pub type IdentityFn = fn(&'static ModelSpec) -> Result<(String, u32)>;

pub struct ModelSpec {
    /// Human name for messages (`f2llm-80m`).
    pub name: &'static str,
    /// `EGR_EMBEDDER` / `--embedder` value (`f2llm`).
    pub cli_name: &'static str,
    /// Env override for the artifact directory, if this model has one.
    pub dir_env: Option<&'static str>,
    /// Default artifact directory, relative to the crate root.
    pub default_dir: &'static str,
    /// Tokenizer file inside `dir()` (all shipped models ship one).
    pub tokenizer: &'static str,
    /// Weight file per runtime. A runtime missing here cannot run this model.
    pub weights: &'static [(RuntimeKind, &'static str)],
    /// Files required for EVERY runtime, checked before any load. The identity
    /// anchor lives here: `model_int8.onnx` is the canonical weights blob, so
    /// it must be present even on a burn run (see the module doc, point 2).
    pub always_required: &'static [&'static str],
    /// Output width. Advisory for a model whose width is a knob (gemma MRL):
    /// `identity()` returns the effective one.
    pub dim: u32,
    /// Which ceremony template decorates input (`ceremony.rs`). The f2llm/gemma
    /// constructors read it, so the registry stays the one statement of "this
    /// model's documents are decorated THIS way".
    pub ceremony: Kind,
    /// How the model pools. The constructor passes it into the runtime's
    /// [`crate::infer::LoadRequest`], so a backend never has to guess and a
    /// wrong pairing fails at load instead of producing wrong vectors.
    pub pooling: Pooling,
    /// Extra ONNX graph inputs the export declares (ignored by other runtimes).
    pub graph: GraphInputs,
    pub runtimes: &'static [RuntimeKind],
    /// Participates in auto-detection. `false` for the stub, which is the
    /// documented fallback rather than a detected model, and `false` for a
    /// judge — auto-detection answers "what fills the index".
    pub auto_detect: bool,
    /// Embedder or judge. [`pick`] and `EGR_EMBEDDER` filter on it, so a judge
    /// can never be selected as the thing that writes vectors.
    pub role: Role,
    pub open: OpenFn,
    /// Present for judges, `None` for embedders. A separate slot rather than
    /// an `Option` inside `open`: the two return different types, and a
    /// shared slot would need a downcast at every call site.
    pub open_scorer: Option<OpenScorerFn>,
    pub identity: IdentityFn,
}

impl ModelSpec {
    /// Resolved artifact directory: the model's env override, else the default
    /// under the crate root.
    pub fn dir(&self) -> PathBuf {
        if let Some(key) = self.dir_env {
            if let Ok(dir) = std::env::var(key) {
                return dir.into();
            }
        }
        Path::new(env!("CARGO_MANIFEST_DIR")).join(self.default_dir)
    }

    pub fn tokenizer_path(&self, dir: &Path) -> PathBuf {
        dir.join(self.tokenizer)
    }

    /// Path of this runtime's weight file, if the model ships one for it.
    pub fn weights_for(&self, dir: &Path, kind: RuntimeKind) -> Option<PathBuf> {
        self.weights
            .iter()
            .find(|(rt, _)| *rt == kind)
            .map(|(_, name)| dir.join(name))
    }

    /// True when every artifact this runtime needs is on disk. A missing file
    /// is not an error here (auto-detection asks); the OPEN path is where a
    /// missing artifact must fail loudly, with a path.
    pub fn ready(&self, kind: RuntimeKind) -> bool {
        let dir = self.dir();
        let weights = match self.weights_for(&dir, kind) {
            Some(p) => p,
            None => return false,
        };
        weights.is_file()
            && self.tokenizer_path(&dir).is_file()
            && self.always_required.iter().all(|f| dir.join(f).is_file())
    }
}

/// Registry order IS auto-detection order: preferred model first, the stub last
/// as the documented fallback (SPEC §5: f2llm, then gemma, then stub). A client
/// that disagreed with this order would name the wrong socket, which is why
/// [`pick`] is the only reader.
pub static MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "f2llm-80m",
        cli_name: "f2llm",
        dir_env: Some("EGR_F2LLM_DIR"),
        default_dir: "models/f2llm80",
        tokenizer: "tokenizer.json",
        weights: &[
            (RuntimeKind::Ort, "model_int8.onnx"),
            (RuntimeKind::Burn, "model.safetensors"),
        ],
        // The ONNX int8 blob is the identity anchor for every index built to
        // date; requiring it under burn is what keeps `model_id` — and
        // therefore the swap gate — identical across runtimes.
        always_required: &["model_int8.onnx"],
        dim: crate::f2llm::F2LLM_DIM as u32,
        ceremony: Kind::F2llm,
        pooling: Pooling::LastToken,
        graph: GraphInputs {
            position_ids: true,
            zero_multimodal: false,
        },
        runtimes: &[RuntimeKind::Ort, RuntimeKind::Burn],
        auto_detect: true,
        role: Role::Embedder,
        open: open_f2llm,
        open_scorer: None,
        identity: identity_f2llm,
    },
    ModelSpec {
        name: "gemma-2-q8",
        cli_name: "gemma",
        dir_env: None,
        default_dir: "models/embeddinggemma-2",
        tokenizer: "tokenizer.json",
        // gemma's q8 weights are a graph file plus an external-data blob; both
        // are required, and both are listed in `always_required`. The burn arm
        // reads the official bf16 safetensors of the SAME weights (verified
        // max_absolute_difference 0.0 against google/embeddinggemma-2), so the
        // MRL/pooling math is shared and only the kernel differs.
        weights: &[
            (RuntimeKind::Ort, "model_quantized.onnx"),
            (RuntimeKind::Burn, "model.safetensors"),
        ],
        always_required: &["model_quantized.onnx", "model_quantized.onnx_data"],
        dim: 256,
        ceremony: Kind::Gemma,
        // `Mean`, not `GraphPooled`: the ort export's graph pools and normalizes
        // internally, while the burn port has no graph and pools in Rust. Both
        // are the same arithmetic (mean over real tokens after the 512->768
        // projection), and the registry states the OPERATION because that is
        // what a runtime has to implement.
        pooling: Pooling::Mean,
        graph: GraphInputs {
            position_ids: false,
            zero_multimodal: true,
        },
        // Two runtimes, two encodings of the same weights. `model_id` is
        // runtime-free by construction (see the module doc), so switching
        // engines on an existing index is a numerics question (ADR-001 §8),
        // never a swap-gate one.
        runtimes: &[RuntimeKind::Ort, RuntimeKind::Burn],
        auto_detect: true,
        role: Role::Embedder,
        open: open_gemma,
        open_scorer: None,
        identity: identity_gemma,
    },
    ModelSpec {
        name: "hs-rerank-1",
        cli_name: "hs1",
        dir_env: Some("EGR_HS1_DIR"),
        default_dir: "models/hs-rerank-1",
        tokenizer: "tokenizer.json",
        // The graph and its external-data blob are ONE artifact: the export
        // was already split (`initializer_cutoff_factor: 2.0`), ORT resolves
        // `model.onnx.data` relative to `model.onnx`, and both must be listed
        // so `ready()`/`identity()` see the same pair. Do not re-split it.
        // The ONNX graph + its external-data blob (the shipped baseline) AND
        // the F16 safetensors (the GPU/burn arm, `cf650b6`). Both paths are the
        // SAME weights, which is why `identities` below hashes only the graph.
        weights: &[
            (RuntimeKind::Ort, "model.onnx"),
            (RuntimeKind::Burn, "model.safetensors"),
        ],
        always_required: &["model.onnx", "model.onnx.data"],
        // No output width: a cross-encoder emits one scalar per pair. `0` is
        // the honest value and every consumer that wants a vector refuses a
        // judge before reading it (see `Role`).
        dim: 0,
        ceremony: Kind::Judge,
        // `GraphScalar` is what a pair scorer asserts: the graph's own CLS
        // pooling produced `[batch, 1]`, so the runtime pools nothing.
        pooling: Pooling::GraphScalar,
        graph: GraphInputs {
            // ModernBERT with `position_embedding_type: sans_pos` has no
            // learned position table and the export declares no such input.
            position_ids: false,
            zero_multimodal: false,
        },
        // TWO runtimes now. ort is the baseline (ADR-001), burn is the GPU
        // path the whole exercise exists for: on ORT the judge costs the daemon
        // ~500-600 MB of system RAM it never returns, and burn-Vulkan moves the
        // weights and the arena to VRAM instead (see `modernbert_scorer`).
        runtimes: &[RuntimeKind::Ort, RuntimeKind::Burn],
        auto_detect: false,
        role: Role::Judge,
        open: open_hs1_must_not_embed,
        open_scorer: Some(open_hs1_scorer),
        identity: identity_hs1,
    },
    ModelSpec {
        name: "stub",
        cli_name: "stub",
        dir_env: None,
        default_dir: "",
        tokenizer: "",
        weights: &[],
        always_required: &[],
        dim: STUB_DIM,
        ceremony: Kind::Stub,
        pooling: Pooling::Hash,
        graph: GraphInputs {
            position_ids: false,
            zero_multimodal: false,
        },
        runtimes: &[RuntimeKind::Ort],
        auto_detect: false,
        role: Role::Embedder,
        open: open_stub,
        open_scorer: None,
        identity: |_| Ok((format!("stub-{STUB_DIM}"), STUB_DIM)),
    },
];

/// The stub entry — the fallback, not a detected model.
pub fn stub_spec() -> &'static ModelSpec {
    MODELS
        .iter()
        .find(|s| s.cli_name == "stub")
        .expect("the registry always carries the stub arm")
}

/// Look up ANY entry by name (embedder or judge). Callers that must not be
/// handed a judge use [`embedder_by_cli_name`] instead — that is the
/// distinction `Role` exists for, and `EGR_EMBEDDER` is the dangerous one.
pub fn by_cli_name(name: &str) -> Option<&'static ModelSpec> {
    MODELS.iter().find(|s| s.cli_name == name)
}

/// The embedder-scoped lookup: `None` for a judge name, so `EGR_EMBEDDER=hs1`
/// is rejected with the valid embedder list instead of replacing the index
/// model with a cross-encoder.
pub fn embedder_by_cli_name(name: &str) -> Option<&'static ModelSpec> {
    MODELS
        .iter()
        .find(|s| s.cli_name == name && s.role == Role::Embedder)
}

/// Valid `--embedder`/`EGR_EMBEDDER` names, in registry order, for the loud
/// error a typo must produce.
pub fn cli_names() -> String {
    embedder_cli_names()
}

/// Valid embedder names (the `--embedder` affordance). Judges are named by
/// `--judge` instead — listing `hs1` here would invite exactly the swap this
/// registry refuses.
pub fn embedder_cli_names() -> String {
    MODELS
        .iter()
        .filter(|s| s.role == Role::Embedder)
        .map(|s| s.cli_name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// The judge entry `quick` uses when `--judge hs1` is selected.
pub fn judge_spec() -> &'static ModelSpec {
    MODELS
        .iter()
        .find(|s| s.cli_name == "hs1")
        .expect("the registry always carries the hs1 judge")
}

/// The model auto-detection picks for this runtime: registry order, first entry
/// whose artifacts are present. The stub is returned when nothing else is — an
/// answer, not an error (a fresh box must still be able to run tests).
pub fn pick(kind: RuntimeKind) -> &'static ModelSpec {
    MODELS
        .iter()
        .find(|s| s.role == Role::Embedder && s.auto_detect && s.ready(kind))
        .unwrap_or_else(|| stub_spec())
}

// ---------------------------------------------------------------------------
// Per-model constructors + identity
// ---------------------------------------------------------------------------

fn open_stub(
    _spec: &'static ModelSpec,
    _kind: RuntimeKind,
) -> Result<(Box<dyn Embedder>, LoadTimings)> {
    Ok((
        Box::new(crate::embedder::StubEmbedder::new(STUB_DIM)),
        LoadTimings::default(),
    ))
}

fn open_f2llm(
    spec: &'static ModelSpec,
    kind: RuntimeKind,
) -> Result<(Box<dyn Embedder>, LoadTimings)> {
    let (e, t) = crate::f2llm::F2llmEmbedder::open_in_timed(spec, kind)?;
    Ok((Box::new(e), t))
}

fn identity_f2llm(spec: &'static ModelSpec) -> Result<(String, u32)> {
    let dir = spec.dir();
    let onnx = dir.join("model_int8.onnx");
    anyhow::ensure!(
        onnx.is_file(),
        "F2LLM artifacts are missing from {} — cannot identify the model. \
         Restore models/f2llm80/ (see its README) or set EGR_F2LLM_DIR.",
        dir.display()
    );
    Ok((crate::embedder::model_id_for(&dir, &onnx)?, spec.dim))
}

fn open_gemma(
    // `_spec`: only the burn arm reads it (the ort arm's constructor resolves
    // the directory itself). Named with the underscore so the default build,
    // where that arm is compiled out, stays warning-free without an
    // allow(unused) that would also hide a future real dead parameter.
    _spec: &'static ModelSpec,
    kind: RuntimeKind,
) -> Result<(Box<dyn Embedder>, LoadTimings)> {
    match kind {
        // The shipped baseline: the q8 ONNX graph with its own multimodal
        // inputs, graph pooling and MRL slice.
        RuntimeKind::Ort => {
            let (e, t) = GemmaEmbedder::open_timed()?;
            Ok((Box::new(e), t))
        }
        // The burn arm: same weights (official bf16 safetensors), same
        // ceremony/limits/MRL helpers, different kernel. Its dispatch lives in
        // `infer::burn_rt` (Pooling::Mean -> gemma2_rt).
        RuntimeKind::Burn => {
            #[cfg(feature = "burn-rt")]
            {
                let (e, t) = crate::infer::gemma2_seam::GemmaBurnEmbedder::open_timed(_spec, kind)?;
                Ok((Box::new(e), t))
            }
            #[cfg(not(feature = "burn-rt"))]
            {
                // Unreachable through `open_model` (the runtime list is
                // feature-independent, but `infer::runtime` refuses burn on
                // this build first). Named anyway so the arm cannot become a
                // silent `Ort` load if that ordering ever changes.
                anyhow::bail!(
                    "gemma on the burn runtime needs `--features burn-rt`; this binary was not \
                     built with it ({} requested)",
                    kind.as_str()
                )
            }
        }
    }
}

/// hs1 is not an embedder, and this is where that becomes an error instead of
/// a comment. Reaching here means something asked the registry to EMBED with
/// the cross-encoder — which would either fail deep inside ORT (no vector
/// output) or, worse, hand a caller a bogus id that replaced f2llm's in an
/// existing index.
fn open_hs1_must_not_embed(
    spec: &'static ModelSpec,
    _kind: RuntimeKind,
) -> Result<(Box<dyn Embedder>, LoadTimings)> {
    anyhow::bail!(
        "`{}` is a cross-encoder JUDGE, not an embedder: it scores a (query, document) \
         pair and emits no vector, so it cannot fill an index. Keep f2llm (or gemma) as \
         the embedder and select hs1 with `--judge hs1` / EGR_JUDGE=hs1, which is where \
         it belongs.",
        spec.name
    )
}

fn open_hs1_scorer(
    spec: &'static ModelSpec,
    kind: RuntimeKind,
) -> Result<(Box<dyn Scorer>, LoadTimings)> {
    // The tokenizer, attention budget and truncation evidence are the
    // judge module's business; the graph comes through `infer::load_scorer`,
    // so there is still exactly one place that assembles a cross-encoder's
    // `LoadRequest`.
    crate::judge::open_cross_encoder(spec, kind)
}

fn identity_hs1(spec: &'static ModelSpec) -> Result<(String, u32)> {
    let dir = spec.dir();
    for f in spec.always_required {
        anyhow::ensure!(
            dir.join(f).is_file(),
            "hs1 artifacts are missing from {} ({f} absent) — stage model.onnx + \
             model.onnx.data + tokenizer.json, or run with --judge embedder",
            dir.display()
        );
    }
    // Hash the GRAPH and the TOKENIZER, not the external-data blob: the blob
    // is the weights and the graph pins them, but hashing 160 MB on every
    // `quick` would cost more than the rerank itself (the same argument
    // `cached_identity` documents). The graph file is small and changes with
    // any re-export, which is what identity needs to notice.
    let w = crate::embedder::cached_identity(&dir.join("model.onnx"))?;
    let t = crate::embedder::cached_identity(&spec.tokenizer_path(&dir))?;
    // dim 0: a judge has no vector width. Consumers that want one check
    // `role` first.
    Ok((format!("hs-rerank-1:{}:{}", &w[..16], &t[..16]), 0))
}

fn identity_gemma(spec: &'static ModelSpec) -> Result<(String, u32)> {
    let dir = spec.dir();
    for f in spec.always_required {
        anyhow::ensure!(
            dir.join(f).is_file(),
            "gemma artifacts are missing from {} ({f} absent) — cannot identify the model",
            dir.display()
        );
    }
    // Same components `verify_artifacts` hashes for identity: the weights blob
    // and the tokenizer (SPEC §5.5), through `cached_identity` so the second
    // invocation is a stat rather than a 313 MB read.
    let w = crate::embedder::cached_identity(&dir.join("model_quantized.onnx_data"))?;
    let t = crate::embedder::cached_identity(&spec.tokenizer_path(&dir))?;
    // Mirrors the 128/256/512/768 gate in `GemmaEmbedder::open_in_timed`; an
    // invalid value errors on both paths, and a disagreement is caught by the
    // daemon ping's dim comparison.
    let dim = match std::env::var("EGR_MRL_DIM") {
        Ok(v) => v
            .parse::<u32>()
            .with_context(|| format!("EGR_MRL_DIM={v:?} is not a number"))?,
        Err(_) => spec.dim,
    };
    Ok((format!("gemma-2-q8:{}:{}", &w[..16], &t[..16]), dim))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::RuntimeKind;

    /// The registry is the single constructor path, so its invariants are the
    /// contract every command depends on. Checked here rather than in a command
    /// test because this is where a new model would break them.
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

    /// `EGR_GEMMA_GQA` / `EGR_BURN_DEVICE` parsers refuse junk instead of
    /// defaulting: a typo must not silently pick a different kernel or device
    /// (that is how an afternoon of measurements gets mislabelled).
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

    /// `--embedder <typo>` must fail naming every valid value, not just the
    /// first: the message is the whole affordance. Every EMBEDDER, that is —
    /// a judge is deliberately absent, because offering `hs1` as an
    /// `--embedder` value would invite the one swap this registry refuses.
    #[test]
    fn cli_names_covers_every_embedder_and_no_judge() {
        let names = cli_names();
        for spec in MODELS.iter().filter(|s| s.role == Role::Embedder) {
            assert!(
                names.contains(spec.cli_name),
                "cli_names() omits {}: {names}",
                spec.cli_name
            );
        }
        for spec in MODELS.iter().filter(|s| s.role == Role::Judge) {
            assert!(
                !names.contains(spec.cli_name),
                "cli_names() must not offer the judge {}: {names}",
                spec.cli_name
            );
            assert!(
                embedder_by_cli_name(spec.cli_name).is_none(),
                "a judge must not resolve through the embedder lookup"
            );
        }
        assert!(by_cli_name("nope").is_none());
    }

    /// Role invariants: an embedder declares a width and an embed
    /// constructor; a judge declares neither a width nor an embedder
    /// constructor, and the judge entry exists with a scorer constructor.
    /// These are the registry-side half of "hs1 can never fill the index".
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
}
