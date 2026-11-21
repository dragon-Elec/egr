//! What a daemon holds: lazily-loaded models, one table per capability.
//!
//! The daemon used to hold exactly one `Box<dyn Embedder>`, loaded before
//! `bind` and immutable afterwards. That made "one daemon per (model_id,
//! runtime)" a fact of the process rather than a choice, and it is why the
//! socket had to be named after the model. Both are gone: one socket serves
//! many models, and a model is loaded the first time somebody asks for it.
//!
//! ## Why two maps and not one
//!
//! An embedder produces a vector and can fill `vectors.bin`. A scorer produces
//! ONE scalar per pair and cannot. They are different traits
//! ([`Embedder`] / [`Scorer`]) precisely so a score cannot be routed into
//! an index, so they are held apart here too — a single `Box<dyn Any>` table
//! would undo that guarantee at the one place it matters most.
//!
//! ## Why the serial queue still holds
//!
//! Everything in here is touched ONLY by the worker thread, between jobs. That
//! is what makes lazy loading and idle eviction safe without a lock: there is
//! no second thread to race, and SPEC §2.1's "one forward in flight" is a
//! property of the loop, not of the map. Do not hand this type to the listener
//! thread.
//!
//! ## Load cost, and why it is paid here
//!
//! A cold load is ~578 ms (session 329 + tokenizer 248, SPEC §2). Paying it in
//! the worker blocks the queue for that long — which is exactly what the old
//! eager load did at startup, except that now it is paid by the first caller
//! who needs it rather than by every `serve` invocation, including the ones
//! that never embed anything.

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One resident, as `stats` reports it.
///
/// RSS is deliberately absent: every resident shares one process heap and the
/// weights are mmap'd, so a per-model RSS figure would be a fabrication. The
/// daemon reports the process total plus this table of what is loaded.
#[derive(Clone, Debug)]
pub(crate) struct ResidentInfo {
    pub label: String,
    pub kind: &'static str,
    pub model_id: String,
    /// `ort` or `burn`. Part of the residency identity, not decoration: the
    /// same weights can be held twice and only one of the two produces
    /// vectors the index can compare.
    pub runtime: &'static str,
    pub idle_s: u64,
}

use crate::embedder::Embedder;
use crate::infer::RuntimeKind;
use crate::judge::Scorer;
use crate::models::registry;

/// A model the daemon is holding, plus when it was last asked for.
struct Resident<T> {
    model: T,
    last_used: Instant,
    /// Recorded so eviction and `stats` can name it without a reverse lookup
    /// through the registry (which would need the `ModelSpec` to still exist).
    label: String,
}

/// Everything resident in one daemon, keyed by `(model_id, runtime)`.
///
/// The runtime is part of the key, not a property of the process: the same
/// weights can be held twice, once per backend, and they produce vectors the
/// other cannot be compared against. A burn client that landed on an
/// ort-resident model would write burn vectors into an ort index — the exact
/// cross-runtime contamination `infer::socket_key` used to prevent by giving
/// each runtime its own socket. One socket cannot do that, so the key does.
pub(crate) struct Residents {
    embedders: HashMap<(String, RuntimeKind), Resident<Box<dyn Embedder>>>,
    scorers: HashMap<(String, RuntimeKind), Resident<Box<dyn Scorer>>>,
    /// Loads performed, per kind. Reported by `stats` so an operator can tell
    /// "cold and slow" from "warm and slow".
    pub(super) embedder_loads: u64,
    pub(super) scorer_loads: u64,
    /// Wall time spent inside `open`, cumulative. The number the ~820 ms
    /// per-invocation judge load is meant to disappear from.
    pub(super) load_ms: u64,
    /// A snapshot the LISTENER thread can read without touching the maps.
    ///
    /// `ping`/`stats` must answer while a forward is in flight, so they cannot
    /// take the worker's table. The worker republishes after every job and
    /// every eviction; a `stats` that lags by one request is honest, a `stats`
    /// that blocks behind a 4 s batch is not.
    shared: Arc<Mutex<Vec<ResidentInfo>>>,
}

impl Residents {
    pub(crate) fn new() -> Self {
        Self {
            embedders: HashMap::new(),
            scorers: HashMap::new(),
            embedder_loads: 0,
            scorer_loads: 0,
            load_ms: 0,
            shared: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// A table pre-seeded with one embedder, keyed by that embedder's own
    /// `model_id` — the unit-test seam, so a worker test can exercise the
    /// queue without touching the registry or the filesystem.
    #[cfg(test)]
    pub(crate) fn with_stub_embedder(model: Box<dyn Embedder>) -> Self {
        let mut r = Self::new();
        let id = model.model_id().to_string();
        r.embedders.insert(
            (id.clone(), RuntimeKind::Ort),
            Resident {
                label: id,
                model,
                last_used: Instant::now(),
            },
        );
        r
    }

    /// The embedder for `model_id` on `kind`, loading it if this is the first
    /// request for that pair.
    ///
    /// `model_id` is the hashed artifact identity the client sends. An id the
    /// registry does not know is a REFUSAL naming what is resident — never a
    /// silent substitution, which would hand a client vectors from a model it
    /// did not ask for and put them in an index under the wrong identity.
    ///
    /// A runtime the model does not support is refused too, and so is a burn
    /// request on a build without `burn-rt` — loudly, naming the feature.
    pub(super) fn embedder(
        &mut self,
        model_id: &str,
        kind: RuntimeKind,
    ) -> Result<&mut Box<dyn Embedder>> {
        let key = (model_id.to_string(), kind);
        if !self.embedders.contains_key(&key) {
            let spec = resolve_embedder(model_id, kind)?;
            let (model, ms) = load_embedder(spec, kind)?;
            self.embedder_loads += 1;
            self.load_ms += ms;
            self.embedders.insert(
                key.clone(),
                Resident {
                    model,
                    last_used: Instant::now(),
                    label: spec.name.to_string(),
                },
            );
        }
        self.touch_embedder(&key);
        Ok(&mut self
            .embedders
            .get_mut(&key)
            .expect("just inserted or already present")
            .model)
    }

    /// The scorer for `model_id`, loading it if this is the first request.
    ///
    /// A judge's `model_id` is its own hashed identity and is deliberately
    /// never the index's: the two are different artifacts with different
    /// output shapes (see `models::registry::Role`).
    pub(super) fn scorer(
        &mut self,
        model_id: &str,
        kind: RuntimeKind,
    ) -> Result<&mut Box<dyn Scorer>> {
        let key = (model_id.to_string(), kind);
        if !self.scorers.contains_key(&key) {
            let spec = resolve_scorer(model_id, kind)?;
            let (model, ms) = load_scorer(spec, kind)?;
            self.scorer_loads += 1;
            self.load_ms += ms;
            self.scorers.insert(
                key.clone(),
                Resident {
                    model,
                    last_used: Instant::now(),
                    label: spec.name.to_string(),
                },
            );
        }
        self.touch_scorer(&key);
        Ok(&mut self
            .scorers
            .get_mut(&key)
            .expect("just inserted or already present")
            .model)
    }

    fn touch_embedder(&mut self, key: &(String, RuntimeKind)) {
        if let Some(r) = self.embedders.get_mut(key) {
            r.last_used = Instant::now();
        }
        self.publish();
    }

    fn touch_scorer(&mut self, key: &(String, RuntimeKind)) {
        if let Some(r) = self.scorers.get_mut(key) {
            r.last_used = Instant::now();
        }
        self.publish();
    }

    /// Drop every resident whose last use is older than `idle`.
    ///
    /// Per-model, not global: a daemon serving an embedder and a judge should
    /// not free the judge because a bulk index run stopped asking for it, nor
    /// free the embedder because a rerank burst is in progress. Returns the
    /// labels dropped, so the caller can log them — an eviction is a cost the
    /// operator will feel as latency later, so it must not be silent.
    ///
    /// Only ever called from the worker loop, between jobs: there is no request
    /// in flight that could hold a reference into a map being pruned.
    pub(super) fn evict_idle(&mut self, idle: Duration) -> Vec<String> {
        if idle.is_zero() {
            return Vec::new();
        }
        let mut dropped = Vec::new();
        self.embedders.retain(|_, r| {
            let keep = r.last_used.elapsed() < idle;
            if !keep {
                dropped.push(format!("embedder {}", r.label));
            }
            keep
        });
        self.scorers.retain(|_, r| {
            let keep = r.last_used.elapsed() < idle;
            if !keep {
                dropped.push(format!("scorer {}", r.label));
            }
            keep
        });
        if !dropped.is_empty() {
            self.publish();
        }
        dropped
    }

    /// The embedder for a request that carries no explicit `model_id`.
    ///
    /// `Embed { model_id: None }` means "the daemon's default", which for an
    /// EMBEDDER is well-defined: the registry's auto-detected pick. Scoring
    /// has no such default (a judge is never the index model), so this entry
    /// point is embedder-only on purpose.
    pub(super) fn embedder_of_request(
        &mut self,
        model_id: Option<&str>,
        runtime: Option<&str>,
    ) -> Result<&mut Box<dyn Embedder>> {
        // An unknown runtime string is a REFUSAL, not a silent default: a typo
        // in `--infer-runtime` must not quietly put ort vectors in a burn
        // index. `None` means "this build's default", which is what an older
        // client that predates the field sends.
        let kind = match runtime {
            Some(r) => RuntimeKind::parse_public(r).with_context(|| {
                format!("request names runtime {r:?}, which is not `ort` or `burn`")
            })?,
            None => RuntimeKind::resolved()?,
        };
        match model_id {
            // The wire's `model_id` is the dispatch key. It used to be a
            // rejection check only — a daemon serving one model could afford
            // nothing better. Now it decides WHICH resident runs.
            Some(id) => self.embedder(id, kind),
            // No name: a client that predates multi-model, or one that wants
            // the default. Resolve it exactly the way `serve` names `ping`.
            None => {
                let spec = registry::pick(kind);
                let id = (spec.identity)(spec)?;
                self.embedder(&id.0, kind)
            }
        }
    }

    /// The scorer for a `Request::Score`.
    ///
    /// A missing `model_id` is refused rather than defaulted: the default
    /// judge is a CLIENT policy (`--judge`, which can fall back to the embedder
    /// when hs1 is unstaged), and a daemon that guessed would silently decide
    /// the ranking for a client that asked for something else.
    pub(super) fn scorer_request(
        &mut self,
        model_id: Option<&str>,
        runtime: Option<&str>,
    ) -> Result<&mut Box<dyn Scorer>> {
        let id = model_id.with_context(|| {
            "Request::Score must name its model_id: the daemon has no default judge, \
             because a scorer's identity is never the index's model_id"
        })?;
        let kind = match runtime {
            Some(r) => RuntimeKind::parse_public(r).with_context(|| {
                format!("score request names runtime {r:?}, which is not `ort` or `burn`")
            })?,
            None => RuntimeKind::resolved()?,
        };
        self.scorer(id, kind)
    }

    /// The listener-visible snapshot handle, cloned once at startup.
    pub(crate) fn shared(&self) -> Arc<Mutex<Vec<ResidentInfo>>> {
        self.shared.clone()
    }

    /// Republish the snapshot. Called after every dispatch and every eviction —
    /// the two moments the table can change.
    fn publish(&self) {
        let now = self.describe();
        if let Ok(mut guard) = self.shared.lock() {
            *guard = now;
        }
    }

    /// `(label, kind, model_id, idle_s)` per resident, for `stats --json`.
    ///
    /// RSS is NOT per model: every resident shares one process heap and the
    /// weights are mmap'd, so a per-model RSS figure would be a fabrication.
    /// `stats` reports the process total and this table of what is loaded, and
    /// says which kind of backing each resident uses.
    fn describe(&self) -> Vec<ResidentInfo> {
        let mut out = Vec::new();
        for ((id, kind), r) in &self.embedders {
            out.push(ResidentInfo {
                label: r.label.clone(),
                kind: "embedder",
                model_id: id.clone(),
                runtime: kind.as_str(),
                idle_s: r.last_used.elapsed().as_secs(),
            });
        }
        for ((id, kind), r) in &self.scorers {
            out.push(ResidentInfo {
                label: r.label.clone(),
                kind: "scorer",
                model_id: id.clone(),
                runtime: kind.as_str(),
                idle_s: r.last_used.elapsed().as_secs(),
            });
        }
        out.sort_by(|a, b| (&a.label, a.runtime).cmp(&(&b.label, b.runtime)));
        out
    }
}

/// Find the embedder spec whose hashed identity equals `model_id`.
///
/// The registry is the single table (one entry per model, runtime orthogonal),
/// so this is a scan over it rather than a second list that could drift. The
/// identity is computed from the artifacts on disk, which is why a mismatch
/// here means "this daemon does not have those weights" rather than "wrong
/// model" — the client's id IS the artifact hash.
fn resolve_embedder(model_id: &str, kind: RuntimeKind) -> Result<&'static registry::ModelSpec> {
    let mut known = Vec::new();
    for spec in registry::MODELS
        .iter()
        .filter(|s| s.role == registry::Role::Embedder)
    {
        if matches!((spec.identity)(spec), Ok((id, _)) if id == model_id) {
            // Found the model — but can it run on the requested backend? A
            // model that only ships ort weights must refuse a burn request
            // rather than silently load ort: the client asked for burn and
            // would get vectors from a different kernel.
            anyhow::ensure!(
                spec.runtimes.contains(&kind),
                "model `{}` does not support the {} runtime (supported: {}). \
                 This is a property of the model, not the build.",
                spec.name,
                kind.as_str(),
                spec.runtimes
                    .iter()
                    .map(|r| r.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            // And can THIS BINARY run burn at all? `open_model` says so too,
            // but checking here names the missing feature before allocating.
            if kind == RuntimeKind::Burn && !cfg!(feature = "burn-rt") {
                anyhow::bail!(
                    "`{}` on burn needs a binary built with the `burn-rt` feature, and \
                     this one was not. Rebuild with `cargo build --release --features burn-rt`, \
                     or ask for `runtime: ort`. This daemon holds: {}",
                    spec.name,
                    self_label()
                );
            }
            return Ok(spec);
        }
        known.push(spec.cli_name);
    }
    anyhow::bail!(
        "no embedder in this build matches model_id '{model_id}' on {} (known: {}). \
         The daemon serves what its registry can open; the client should run \
         `egr status` or fall back in-process.",
        kind.as_str(),
        known.join(", ")
    )
}

/// What this build can hold, for a refusal that names it.
fn self_label() -> String {
    if cfg!(feature = "burn-rt") {
        "ort + burn (this build has burn-rt)".to_string()
    } else {
        "ort only (this build has no burn-rt feature)".to_string()
    }
}

fn resolve_scorer(model_id: &str, kind: RuntimeKind) -> Result<&'static registry::ModelSpec> {
    let mut known = Vec::new();
    for spec in registry::MODELS
        .iter()
        .filter(|s| s.role == registry::Role::Judge)
    {
        if matches!((spec.identity)(spec), Ok((id, _)) if id == model_id) {
            anyhow::ensure!(
                spec.runtimes.contains(&kind),
                "scorer `{}` does not support the {} runtime (supported: {})",
                spec.name,
                kind.as_str(),
                spec.runtimes
                    .iter()
                    .map(|r| r.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if kind == RuntimeKind::Burn && !cfg!(feature = "burn-rt") {
                anyhow::bail!(
                    "scorer `{}` on burn needs a binary built with the `burn-rt` feature, and \
                     this one was not. This daemon holds: {}",
                    spec.name,
                    self_label()
                );
            }
            return Ok(spec);
        }
        known.push(spec.cli_name);
    }
    anyhow::bail!(
        "no scorer in this build matches model_id '{model_id}' on {} (known: {}). \
         A scorer's id is its own artifact hash and is never an index model_id.",
        kind.as_str(),
        known.join(", ")
    )
}

fn load_embedder(
    spec: &'static registry::ModelSpec,
    kind: RuntimeKind,
) -> Result<(Box<dyn Embedder>, u64)> {
    let t = Instant::now();
    let (model, timings) = crate::infer::open_model(spec, kind)
        .with_context(|| format!("load embedder `{}` on {}", spec.name, kind.as_str()))?;
    let ms = t.elapsed().as_millis() as u64;
    // Same visibility rule as the rest of the daemon: a cold load is the
    // difference between 6 ms and 600 ms, so it must be visible on stderr.
    eprintln!(
        "serve: loaded embedder {} (dim {}, {ms} ms; session {} ms, tokenizer {} ms)",
        spec.name,
        model.dim(),
        timings.session_load_ms,
        timings.tokenizer_load_ms
    );
    Ok((model, ms))
}

fn load_scorer(
    spec: &'static registry::ModelSpec,
    kind: RuntimeKind,
) -> Result<(Box<dyn Scorer>, u64)> {
    // `open_scorer` is the registry's own constructor for this model, i.e. the
    // SAME path `judge::open` takes in-process — ceremony, tokenizer and
    // truncation policy included. Going through `infer::load_scorer` here
    // would yield a bare graph with no tokenizer, which cannot score text.
    let open = spec
        .open_scorer
        .with_context(|| format!("`{}` is registered without a scorer constructor", spec.name))?;
    let t = Instant::now();
    let (model, _load) = open(spec, kind)
        .with_context(|| format!("load scorer `{}` on {}", spec.name, kind.as_str()))?;
    let ms = t.elapsed().as_millis() as u64;
    eprintln!("serve: loaded scorer {} ({ms} ms)", spec.name);
    Ok((model, ms))
}

#[cfg(test)]
mod tests;
