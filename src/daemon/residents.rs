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

/// A refusal that asking again cannot fix: a missing Cargo feature, an unknown
/// `model_id`, or a model that does not ship the requested runtime.
///
/// Why a marker type rather than a boolean at the call site: the classification
/// is made where the reason is KNOWN (inside `resolve_embedder`, at the `bail!`
/// that names the feature) and consumed several frames away in the dispatcher.
/// Threading a bool through would either duplicate the classification or lose
/// it; wrapping keeps one authority.
///
/// The distinction is not cosmetic. The daemon's fallback exists so it can
/// never be LESS reliable than in-process (SPEC §2.1) — and for a permanent
/// refusal, in-process fails identically. Reporting "the client falls back
/// in-process" there was a real lie in a shipped error envelope, and the hint
/// that came with it (`retry`, `--no-daemon`) made the run worse.
#[derive(Debug)]
struct PermanentRefusal {
    message: String,
    /// The actionable half, sent as the `hint` field. Carried separately
    /// because the hint must tell the caller what to DO — restating "this is
    /// permanent" is not a hint, and mining the message for it at the client
    /// would be guessing at wording this code already knows.
    hint: String,
}

impl std::fmt::Display for PermanentRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PermanentRefusal {}

/// Build the error a permanent refusal carries. Formats exactly like a plain
/// `anyhow::bail!` message, so nothing downstream needs to know it is tagged.
fn permanent(message: String, hint: &str) -> anyhow::Error {
    anyhow::Error::new(PermanentRefusal {
        message,
        hint: hint.to_string(),
    })
}

/// The actionable hint a permanent refusal carries, if this is one.
pub(crate) fn permanent_hint(e: &anyhow::Error) -> Option<&str> {
    e.downcast_ref::<PermanentRefusal>()
        .map(|p| p.hint.as_str())
}

/// True when retrying or falling back in-process could succeed. A permanent
/// refusal answers `false`, and the dispatcher then sends the actionable hint
/// instead of the transient one.
pub(crate) fn is_transient(e: &anyhow::Error) -> bool {
    e.downcast_ref::<PermanentRefusal>().is_none()
}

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

impl ResidentInfo {
    /// One JSON object for the `stats` wire. `runtime` is included because it
    /// IS the residency key: the same `model_id` can be resident on ort and on
    /// burn at once, and a decoder that has to default a missing field will
    /// label both `ort` (measured 2026-11-24). Kept here rather than in
    /// `proto.rs` so that file stays under the 35 KB cap.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"model\":{},\"kind\":{},\"model_id\":{},\"runtime\":{},\"idle_s\":{}}}",
            crate::commands::json_str(&self.label),
            crate::commands::json_str(self.kind),
            crate::commands::json_str(&self.model_id),
            crate::commands::json_str(self.runtime),
            self.idle_s
        )
    }

    /// Decode a `residents` array from a `stats` or `ping` reply.
    ///
    /// Absent, `null` or wrongly shaped is EMPTY, not an error: the field is
    /// additive rather than a protocol bump, so an older daemon omits it and
    /// every consumer treats the table as telemetry. A row missing `model` or
    /// `model_id` is dropped instead of invented — a resident with a guessed
    /// name would be worse than an absent one.
    ///
    /// Lives here, next to `to_json`, for the same cap reason the encoder does.
    /// The two directions of one field stay in one file so they cannot drift.
    pub fn list_from_json(v: Option<&crate::proto::Value>) -> Vec<Self> {
        let Some(crate::proto::Value::Arr(items)) = v else {
            return Vec::new();
        };
        items.iter().filter_map(Self::one_from_json).collect()
    }

    fn one_from_json(v: &crate::proto::Value) -> Option<Self> {
        let crate::proto::Value::Obj(fields) = v else {
            return None;
        };
        let get = |k: &str| {
            fields
                .iter()
                .find(|(f, _)| f == k)
                .map(|(_, v)| v)
                .and_then(|v| v.as_str())
        };
        Some(Self {
            label: get("model")?.to_string(),
            // An unfamiliar kind is shown as `resident` rather than dropped:
            // the table exists to say WHAT is loaded, and hiding an entry makes
            // a newer daemon look emptier than it is.
            kind: match get("kind") {
                Some("scorer") => "scorer",
                Some("static") => "static",
                Some("embedder") => "embedder",
                _ => "resident",
            },
            model_id: get("model_id")?.to_string(),
            runtime: match get("runtime") {
                Some("burn") => "burn",
                _ => "ort",
            },
            idle_s: fields
                .iter()
                .find(|(f, _)| f == "idle_s")
                .and_then(|(_, v)| match v {
                    crate::proto::Value::Num(n) => Some(*n as u64),
                    _ => None,
                })
                .unwrap_or(0),
        })
    }
}

/// One embedder identity this daemon could load on demand, as `ping` reports it.
///
/// `ping` used to answer with the daemon's CONFIGURED DEFAULT embedder and
/// nothing else, and a client took that single id as the whole truth — so a
/// daemon already serving f2llm refused a gemma client outright, which sent it
/// to an in-process load (measured 2,428 ms). The daemon is multi-model; this is
/// the list that says so.
///
/// `runtime` is part of the triple because the residency key is
/// `(model_id, runtime)`: advertising gemma on `ort` to a client that resolved
/// `burn` would promise a resident that must not be reused.
#[derive(Clone, Debug)]
pub(crate) struct ServableModel {
    pub model_id: String,
    pub dim: u32,
    pub runtime: &'static str,
}

impl ServableModel {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"model_id\":{},\"dim\":{},\"runtime\":{}}}",
            crate::commands::json_str(&self.model_id),
            self.dim,
            crate::commands::json_str(self.runtime)
        )
    }

    /// Decode a `servable` array. Absent is EMPTY — an older daemon predates the
    /// field, and the caller then falls back to the single-model rule (see
    /// `RemoteEmbedder::connect`).
    pub fn list_from_json(v: Option<&crate::proto::Value>) -> Vec<Self> {
        let Some(crate::proto::Value::Arr(items)) = v else {
            return Vec::new();
        };
        items
            .iter()
            .filter_map(|v| {
                let crate::proto::Value::Obj(fields) = v else {
                    return None;
                };
                let get = |k: &str| {
                    fields
                        .iter()
                        .find(|(f, _)| f == k)
                        .map(|(_, v)| v)
                        .and_then(|v| v.as_str())
                };
                Some(Self {
                    model_id: get("model_id")?.to_string(),
                    dim: fields
                        .iter()
                        .find(|(f, _)| f == "dim")
                        .and_then(|(_, v)| match v {
                            crate::proto::Value::Num(n) => Some(*n as u32),
                            _ => None,
                        })
                        .unwrap_or(0),
                    runtime: match get("runtime") {
                        Some("burn") => "burn",
                        _ => "ort",
                    },
                })
            })
            .collect()
    }
}

/// Every embedder identity this daemon could serve, one row per (model,
/// runtime), for `ping`.
///
/// "Could serve" is `identity()` succeeding. The id IS the artifact hash, so a
/// resolver that succeeds proves the weights and tokenizer are here — and it is
/// the same function the CLIENT calls to decide what to ask for, so the two
/// cannot disagree about what a `model_id` means.
///
/// BOTH runtimes are advertised, not just this daemon's `EGR_INFER_RUNTIME`:
/// residency is keyed `(model_id, runtime)` and the runtime arrives on every
/// request, so what this process can serve does not depend on the environment it
/// happened to start under. A client that resolved burn finds the burn row and
/// attaches; the daemon opens that resident on demand. `burn` is omitted entirely
/// on a build without the feature, because advertising a runtime
/// `resolve_embedder` would refuse is a promise this binary cannot keep.
///
/// `spec.ready(kind)` is checked first because identity alone is runtime-blind:
/// gemma's identity hashes the ONNX blob even when the burn `model.safetensors`
/// is absent, and advertising a resident that would fail to load is a worse
/// answer than a shorter list. A model that is simply not staged for this
/// runtime is absent without noise — that is the ordinary state of a box with
/// two of the three models. A model directory that IS staged but cannot be
/// identified is named on stderr (constraint 6: an error is never swallowed).
pub(crate) fn servable_models() -> Vec<ServableModel> {
    let mut kinds = vec![RuntimeKind::Ort];
    if cfg!(feature = "burn-rt") {
        kinds.push(RuntimeKind::Burn);
    }
    let mut out = Vec::new();
    for kind in kinds {
        for spec in registry::MODELS
            .iter()
            // Static too: `quick`'s stage 1 attaches through this list, and a
            // model the daemon cannot advertise is a model the client loads
            // in-process — the 273 MB defect this seat exists to remove.
            .filter(|s| {
                matches!(s.role, registry::Role::Embedder | registry::Role::Static)
                    && s.runtimes.contains(&kind)
            })
        {
            // The stub ships no weight files at all; every other embedder must
            // have this runtime's weights before it can be advertised.
            if !spec.weights.is_empty() && !spec.ready(kind) {
                continue;
            }
            match (spec.identity)(spec) {
                Ok((model_id, dim)) => out.push(ServableModel {
                    model_id,
                    dim,
                    runtime: kind.as_str(),
                }),
                Err(e) => {
                    let dir = spec.dir();
                    if dir.is_dir() && !crate::commands::quiet() {
                        eprintln!(
                            "serve: `{}` is staged at {} but cannot be served on {} ({e:#})",
                            spec.name,
                            dir.display(),
                            kind.as_str()
                        );
                    }
                }
            }
        }
    }
    out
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
    /// What KIND of model this is (`embedder` / `scorer` / `static`). Stored,
    /// not derived from which map it sits in: a static filter lives in the
    /// embedder table (it produces vectors) but is NOT an index embedder, and
    /// `status --fleet` calling it one would be the lie `Role` exists to stop.
    role: &'static str,
}

/// The `ResidentInfo.kind` string for a role. One owner, so the encoder and
/// the decoder cannot disagree.
fn role_label(role: registry::Role) -> &'static str {
    match role {
        registry::Role::Embedder => "embedder",
        registry::Role::Judge => "scorer",
        registry::Role::Static => "static",
    }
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
                role: "embedder",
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
                    role: role_label(spec.role),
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
                    role: role_label(spec.role),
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
                dropped.push(format!("{} {}", r.role, r.label));
            }
            keep
        });
        self.scorers.retain(|_, r| {
            let keep = r.last_used.elapsed() < idle;
            if !keep {
                dropped.push(format!("{} {}", r.role, r.label));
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
    ///
    /// A missing `runtime` IS defaulted, to the judge's own default
    /// (`RuntimeKind::resolved_judge`, GPU when one is usable). That is the
    /// half of this request the DAEMON owns: the client does not probe its own
    /// GPU to name a runtime for a process that may be on another machine's
    /// socket, and the residency key still prevents a burn judge from landing
    /// on an ort one.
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
            // The judge's own resolver (GPU when usable, downgraded to ort when
            // only the ONNX is staged) — the SAME one `serve` warms with.
            None => crate::judge::judge_runtime()?,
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
                kind: r.role,
                model_id: id.clone(),
                runtime: kind.as_str(),
                idle_s: r.last_used.elapsed().as_secs(),
            });
        }
        for ((id, kind), r) in &self.scorers {
            out.push(ResidentInfo {
                label: r.label.clone(),
                kind: r.role,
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
        // Role::Static is here so the daemon can hold potion; it is NOT in
        // `pick`, so no index path can ever select it (see the Role doc).
        .filter(|s| matches!(s.role, registry::Role::Embedder | registry::Role::Static))
    {
        if matches!((spec.identity)(spec), Ok((id, _)) if id == model_id) {
            // Found the model — but can it run on the requested backend? A
            // model that only ships ort weights must refuse a burn request
            // rather than silently load ort: the client asked for burn and
            // would get vectors from a different kernel.
            if !spec.runtimes.contains(&kind) {
                // Permanent: the weights this model ships do not include that
                // backend, so no retry and no in-process run can change it.
                let supported = spec
                    .runtimes
                    .iter()
                    .map(|r| r.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(permanent(
                    format!(
                        "model `{}` does not support the {} runtime (supported: {}). \
                         This is a property of the model, not the build.",
                        spec.name,
                        kind.as_str(),
                        supported
                    ),
                    &format!(
                        "ask for `{}` on a runtime it ships: {}",
                        spec.name, supported
                    ),
                ));
            }
            // And can THIS BINARY run burn at all? `open_model` says so too,
            // but checking here names the missing feature before allocating.
            if kind == RuntimeKind::Burn && !cfg!(feature = "burn-rt") {
                // Permanent: a missing Cargo feature is a build property. The
                // message already names the fix, so the dispatcher must NOT add
                // "falls back in-process" or a `retry` hint.
                return Err(permanent(
                    format!(
                        "`{}` on burn needs a binary built with the `burn-rt` feature, and \
                         this one was not. This daemon holds: {}",
                        spec.name,
                        self_label()
                    ),
                    "rebuild with `cargo build --release --features burn-rt`, \
                     or ask for `runtime: ort`",
                ));
            }
            return Ok(spec);
        }
        known.push(spec.cli_name);
    }
    // Permanent: an id no registry entry can produce will never start
    // matching. (A STAGED model missing its artifacts is a different case —
    // it fails in `load_embedder`, which stays transient, because the user can
    // fix it by running `egr pull`.)
    Err(permanent(
        format!(
            "no embedder in this build matches model_id '{model_id}' on {} (known: {}). \
             The daemon serves what its registry can open.",
            kind.as_str(),
            known.join(", ")
        ),
        &format!(
            "ask for a model this build can hold ({}), or run `egr status` to \
             see what is resident",
            known.join(", ")
        ),
    ))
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

/// Re-shape an [`NoAdapter`](crate::infer::burn_device::NoAdapter) failure into a
/// [`PermanentRefusal`], so the client is told the remedy instead of "retry" and
/// "the client scores in-process" (both false for a missing driver).
///
/// Walks the whole chain: `load_scorer` wraps it in `with_context`, so the
/// nearest error is a plain string.
///
/// `burn_device` is `burn-rt`-gated, so the downcast is too — an ort-only build
/// has no GPU arm to refuse and must still compile.
fn no_adapter_is_permanent(e: anyhow::Error) -> anyhow::Error {
    #[cfg(feature = "burn-rt")]
    {
        if let Some(na) = e
            .chain()
            .find_map(|c| c.downcast_ref::<crate::infer::burn_device::NoAdapter>())
        {
            // Copy the text before `e` is consumed: `na` borrows from it.
            let message = format!("{e:#}");
            let hint = na.hint().to_string();
            return permanent(message, &hint);
        }
    }
    e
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
        .with_context(|| format!("load scorer `{}` on {}", spec.name, kind.as_str()))
        // A missing Vulkan adapter is permanent: in-process fails identically,
        // so "the client scores in-process" would be false. `.context()` keeps
        // the source in the chain, so the downcast still reaches it (measured
        // 2026-11-25: without this the client got the transient hint).
        .map_err(|e| no_adapter_is_permanent(e))?;
    let ms = t.elapsed().as_millis() as u64;
    eprintln!("serve: loaded scorer {} ({ms} ms)", spec.name);
    Ok((model, ms))
}

#[cfg(test)]
mod tests;
