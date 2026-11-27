//! The JUDGE: what decides `egr quick`'s stage-2 order.
//!
//! A judge answers one question — "how relevant is THIS document to THIS
//! query?" — and there are two ways to answer it:
//!
//!   - **cross-encoder** (`hs-rerank-1`): tokenize `(query, document)` as a
//!     PAIR and read one logit out of the graph. Measured better on our own
//!     probe stratum: 36 top-1 / 40 top-3 / MRR .8133, against f2llm's
//!     31 / 39 / .7513. This is the default.
//!   - **embedder** (`f2llm`, `gemma`): embed both sides and take the cosine.
//!     Kept because it is the rollback, and because a box without the hs1
//!     artifacts must still rerank.
//!
//! # Why this module exists at all
//!
//! The two arms produce *different numbers of different kinds*: a cosine is
//! bounded in [-1, 1] and a cross-encoder logit is unbounded. Only the ORDER
//! is comparable, so the trait returns a score plus the provenance that must
//! travel into the JSON (`judge`, `cosine_source`). Nothing above this module
//! is allowed to assume a range.
//!
//! # The one thing that must not happen
//!
//! **A cross-encoder can never become the index embedder.** It emits no
//! vector, `vectors.bin` has no row for it, and `model_id` must not change
//! because the judge changed — that would invalidate every existing index.
//! The types enforce it rather than a comment: [`Scorer`] has no
//! `embed_batch`, [`crate::infer::LoadedScorer`] is separate from
//! `LoadedModel`, and the registry states a `Role::Judge` for hs1 so
//! auto-detection and `EGR_EMBEDDER` cannot pick it.
//!
//! # Cost
//!
//! Load is the expensive part of a judge: hs1 is 160 MB of f32 weights behind
//! a 34 MB tokenizer. A `quick` run pays it once per BOX, not per invocation: a
//! daemon holds the session, and a client with none spawns one (`serve --detach`
//! does the same thing eagerly). This binary links no scorer, so the load always
//! happens in another process — the daemon, or an `egr-gpu --oneshot` child when
//! that spawn cannot happen (see [`open`]). `quick` reports `judge_load` as what
//! THIS process paid, so both routes report 0 and `timings_ms.judge` carries the
//! cost.

use anyhow::{Context, Result};

use crate::ceremony;
use crate::embedder::{self, Embedder, LoadTimings};
use crate::infer::{self, LoadedScorer, RuntimeKind};
use crate::limits::{self, Truncated};

/// The runtime hs1 runs on, WEIGHTS-AWARE.
///
/// This exists so the GPU default cannot turn a staged ONNX into an embedder
/// fallback. The two artifacts are different files: the identity anchor is the
/// ONNX pair (`model.onnx` + `model.onnx.data`, what `SHA256SUMS` pins) and the
/// burn seat reads a second rendering, `model.safetensors`. A box that staged
/// only the ONNX used to work on ort; with the judge defaulting to Vulkan it
/// would resolve burn, find no safetensors, and `open_with` would fall back to
/// **cosine scoring** — a quality cliff dressed as a missing-file note.
///
/// So an UNPINNED GPU choice downgrades to ort when the burn weights are absent
/// and the ort ones are there. A PINNED `--infer-runtime burn` is never
/// downgraded: the user named the runtime, and the existing refusal (which
/// names `model.safetensors`) is the right answer for them.
///
/// Called by the client AND by the daemon (`Score` with no `runtime`), so the
/// seat cannot disagree with itself; one `Once` keeps the note from printing on
/// every score request a daemon serves.
pub(crate) fn judge_runtime() -> Result<RuntimeKind> {
    let rt = RuntimeKind::resolved_judge()?;
    if rt != RuntimeKind::Burn || std::env::var("EGR_INFER_RUNTIME").is_ok() {
        return Ok(rt);
    }
    let spec = crate::models::registry::judge_spec();
    if spec.ready(RuntimeKind::Burn) || !spec.ready(RuntimeKind::Ort) {
        return Ok(rt);
    }
    static NOTED: std::sync::Once = std::sync::Once::new();
    NOTED.call_once(|| {
        embedder::status_line(
            "note: hs1 has no `model.safetensors` (the burn rendering), so the judge runs on \
             ort. Stage models/hs-rerank-1/model.safetensors for the GPU seat.",
        );
    });
    Ok(RuntimeKind::Ort)
}

/// Which judge to use. `Hs1` is the default (measured better); `Embedder`
/// is the rollback and the only arm that works without hs1's artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// `hs-rerank-1`, a cross-encoder: one logit per `(query, document)`.
    Hs1,
    /// The configured embedder, scored by cosine — today's behaviour.
    Embedder,
}

impl Choice {
    pub const DEFAULT: Choice = Choice::Hs1;

    pub fn as_str(self) -> &'static str {
        match self {
            Choice::Hs1 => "hs1",
            Choice::Embedder => "embedder",
        }
    }

    /// `None` on unknown input rather than a silent default: `--judge hs-1`
    /// (typo) must not quietly run the thing the user was trying to avoid.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hs1" | "hs-rerank-1" | "rerank" => Some(Choice::Hs1),
            "embedder" | "f2llm" | "gemma" => Some(Choice::Embedder),
            _ => None,
        }
    }

    /// The value `QuickOptions` carries; spelled once so the CLI, the env and
    /// `quick`'s own default cannot disagree.
    pub fn from_env() -> Result<Self> {
        match std::env::var("EGR_JUDGE") {
            Err(_) => Ok(Choice::DEFAULT),
            Ok(v) => Choice::parse(&v).with_context(|| {
                format!("EGR_JUDGE={v:?} is not a judge — use `hs1` or `embedder` (--judge hs1|embedder)")
            }),
        }
    }
}

/// One `(query, document)` pair, already through the judge's ceremony.
pub struct Pair<'a> {
    pub query: &'a str,
    pub path: &'a str,
    pub body: &'a str,
}

/// A loaded judge. `score` returns ONE number per pair, in input order.
///
/// Raw values, no squashing: hs1's logits are not probabilities and a sigmoid
/// would compress the gaps that decide the ranking. The two arms are not on a
/// common scale — consumers order, they do not compare across judges.
pub trait Scorer: Send + Sync {
    /// What to name in `judge` (and inside `cosine_source`) — the identity of
    /// the thing that decided the order, not the flag the user typed.
    fn name(&self) -> &str;
    /// `"rerank"` for a cross-encoder logit, `"rerank_cosine"` for a cosine.
    /// Feeds `cosine_source` so `cosine` never changes meaning silently.
    fn source(&self) -> &'static str;
    /// Score every pair. ONE batched call for the whole candidate set: over
    /// the daemon each call is a socket round trip, and in-process the batch
    /// is what keeps the forward efficient (see `infer::score_all`).
    fn score(&mut self, pairs: &[Pair<'_>]) -> Result<Vec<f32>>;
    /// Token-cap losses recorded so far — the `Truncated` contract, owned by
    /// the same `limits::enforce_truncated` policy the embedders use.
    fn truncated(&self) -> Truncated {
        Truncated::default()
    }
    fn load(&self) -> LoadTimings {
        LoadTimings::default()
    }
    /// True when a DAEMON answered the scoring (SPEC §7.0). False for both
    /// cross-encoder routes — this process never loads that model, and a
    /// one-shot child is not a daemon — and delegated for the cosine arm, which
    /// shares the embedder's daemon. `false` beside `load_ms() == 0` therefore
    /// means a one-shot child paid the load, and `timings_ms.rerank` carries
    /// it.
    fn via_daemon(&self) -> bool {
        false
    }
    /// False only for a backend that produces no semantics at all (the stub's
    /// hash noise). `quick` skips the rerank rather than ranking by it.
    fn semantic(&self) -> bool {
        true
    }
    /// `timings_ms.judge_load`: the load cost THIS process paid for the
    /// judge. 0 when a daemon served the scoring or nothing was loaded.
    fn load_ms(&self) -> u64 {
        0
    }
    /// `timings_ms.daemon`: socket round trips for the scoring call.
    fn daemon_ms(&self) -> u64 {
        0
    }
}

/// The hs1 arm: a cross-encoder through the runtime seam.
struct CrossEncoder {
    model: Box<dyn LoadedScorer>,
    tokenizer: tokenizers::Tokenizer,
    /// Artifact identity (`hs-rerank-1:<blake3>:<blake3>`). Named in `judge`
    /// so two builds of "hs1" are distinguishable in a JSON diff.
    model_id: String,
    /// Weight+tokenizer load cost, measured around the constructor.
    load_ms: u64,
    max_attention_units: usize,
    limits: limits::Limits,
    truncated: Truncated,
    load: LoadTimings,
}

impl CrossEncoder {
    fn open(spec: &'static crate::models::registry::ModelSpec, rt: RuntimeKind) -> Result<Self> {
        let mut load = LoadTimings::default();
        let dir = spec.dir_or_refuse()?;
        let tok_path = spec.tokenizer_path(&dir);
        // The small graph AND its external-data blob: ORT resolves the
        // reference relative to the graph, so a missing blob is a load
        // failure with an ORT message — checking first makes it a sentence
        // with a path.
        let mut required: Vec<std::path::PathBuf> = vec![tok_path.clone()];
        required.extend(spec.always_required.iter().map(|f| dir.join(f)));
        for f in &required {
            anyhow::ensure!(
                f.is_file(),
                "judge artifact missing: {} — stage models/hs-rerank-1/ (model.onnx + \
                 model.onnx.data + tokenizer.json) or run with --judge embedder",
                f.display()
            );
        }

        let t = std::time::Instant::now();
        let lim = limits::resolve(crate::ceremony::Kind::Judge)?
            .context("hs1 must have a token-limit policy")?;
        let mut tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load judge tokenizer {}: {e}", tok_path.display()))?;
        // Truncation ON, and with the pair strategy HF uses: the LONGER side
        // is cut first, which for a short query and a long slice is exactly
        // the side we can afford to lose. Silent truncation is still refused
        // at the caller (`limits::enforce_truncated`) — this only decides
        // WHICH side gets cut when it happens.
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: lim.token_limit,
                strategy: tokenizers::TruncationStrategy::LongestFirst,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("set judge truncation: {e}"))?;
        load.tokenizer_load_ms = t.elapsed().as_millis() as u64;

        let (model_id, _dim) = (spec.identity)(spec)?;
        let t = std::time::Instant::now();
        let model = infer::load_scorer(spec, rt).with_context(|| {
            format!(
                "load judge `{}` through the {} runtime (--judge embedder scores with the \
                 configured embedder instead and needs no hs1 artifacts)",
                spec.name,
                rt.as_str()
            )
        })?;
        load.session_load_ms = t.elapsed().as_millis() as u64;

        Ok(Self {
            model,
            tokenizer,
            model_id,
            load_ms: load.session_load_ms + load.tokenizer_load_ms,
            max_attention_units: attention_units(),
            limits: lim,
            truncated: Truncated::default(),
            load,
        })
    }
}

/// Attention-unit budget for the judge; same knob and same default as every
/// embedder (`EGR_ATTENTION_UNITS`), because the cost it bounds is the same
/// `rows × max_len²` score buffer.
fn attention_units() -> usize {
    std::env::var("EGR_ATTENTION_UNITS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1_000_000)
}

impl Scorer for CrossEncoder {
    fn name(&self) -> &str {
        &self.model_id
    }
    fn source(&self) -> &'static str {
        "rerank"
    }
    fn truncated(&self) -> Truncated {
        self.truncated
    }
    fn load(&self) -> LoadTimings {
        self.load
    }
    fn load_ms(&self) -> u64 {
        self.load_ms
    }
    fn score(&mut self, pairs: &[Pair<'_>]) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        // The ceremony is the tokenizer's own pair template, so the pieces
        // handed to it are RAW (see `ceremony::pair`).
        let c = ceremony::Ceremony::from_env(crate::ceremony::Kind::Judge);
        let texts: Vec<(String, String)> = pairs
            .iter()
            .map(|p| c.pair(p.query, p.path, p.body))
            .collect();
        let (scores, cut) = infer::score_all(
            self.model.as_mut(),
            &self.tokenizer,
            &texts,
            self.max_attention_units,
            self.limits.token_limit,
        )?;
        limits::accumulate(&mut self.truncated, cut);
        Ok(scores)
    }
}

/// The rollback arm: today's behaviour, the configured embedder + cosine.
struct CosineJudge {
    /// A `backend::Backend`, i.e. the daemon when one answers — the whole
    /// point of keeping this arm (see [`open`]).
    emb: Box<dyn Embedder>,
    load: LoadTimings,
    load_ms: u64,
}

impl Scorer for CosineJudge {
    fn name(&self) -> &str {
        self.emb.model_id()
    }
    fn source(&self) -> &'static str {
        // NOT "rerank": that name has always meant an f2llm cosine, and reusing
        // it for a logit would let two incomparable numbers share a key.
        "rerank_cosine"
    }
    fn truncated(&self) -> Truncated {
        self.emb.truncated()
    }
    fn via_daemon(&self) -> bool {
        self.emb.via_daemon()
    }
    fn semantic(&self) -> bool {
        !self.emb.model_id().starts_with("stub")
    }
    fn load(&self) -> LoadTimings {
        self.load
    }
    fn load_ms(&self) -> u64 {
        self.load_ms
    }
    fn daemon_ms(&self) -> u64 {
        self.emb.daemon_ms()
    }
    fn score(&mut self, pairs: &[Pair<'_>]) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        // ONE batch for [query] + all documents: over the daemon each call is
        // a socket round trip, so per-slice calls would turn the warm win into
        // 28 round trips (the reason the old code batched `[query] + slices`).
        let mut texts: Vec<String> = Vec::with_capacity(pairs.len() + 1);
        texts.push(self.emb.query_input(pairs[0].query));
        for p in pairs {
            texts.push(self.emb.chunk_input(p.path, p.body));
        }
        let v = self.emb.embed_batch(&texts)?;
        anyhow::ensure!(
            v.len() == pairs.len() + 1,
            "judge returned {} vectors for {} texts",
            v.len(),
            texts.len()
        );
        let mut q = v[0].clone();
        normalize(&mut q);
        let dim = q.len();
        v[1..]
            .iter()
            .enumerate()
            .map(|(slot, d)| {
                anyhow::ensure!(
                    d.len() == dim,
                    "judge vector {slot} has width {}, the query has {dim}",
                    d.len()
                );
                Ok(dot(d, &q))
            })
            .collect()
    }
}

fn normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Load the judge, honouring whether the user NAMED it.
///
/// `explicit` says whether the user NAMED this judge (`--judge` or EGR_JUDGE)
/// or it is the default. The distinction decides what a missing artifact
/// means: an explicit request fails with the paths and the remedy, while the
/// DEFAULT falls back to the embedder with a loud note. Without that split,
/// shipping a new default would break every box that never downloaded 195 MB
/// of judge weights — a default must not be able to do that.
pub fn open_with(choice: Choice, explicit: bool) -> Result<Box<dyn Scorer>> {
    if choice == Choice::Hs1 {
        let spec = crate::models::registry::judge_spec();
        // Runtime-BLIND readiness, deliberately. This process has no GPU
        // backend installed (the front end links `egr-core` only), so it cannot
        // answer "will this score on burn or ort" — the daemon or the one-shot
        // child decides that, and answering here picks the wrong rendering: an
        // ONNX-only dir under `--infer-runtime burn` used to be reported as
        // `missing: ` — EMPTY — because every runtime-independent file was
        // present while `model.safetensors` was not (measured 2026-11-23). Ask
        // whether ANY declared runtime's rendering is staged instead.
        let staged = spec.runtimes.iter().any(|k| spec.ready(*k));
        if !staged {
            let mut missing: Vec<String> = spec
                .always_required
                .iter()
                .chain(std::iter::once(&spec.tokenizer))
                .map(|f| spec.dir().join(f).display().to_string())
                .filter(|p| !std::path::Path::new(p).is_file())
                .collect();
            if missing.is_empty() {
                // The identity anchor is present; what is absent is a seat's
                // weights. Name them, or the refusal names nothing.
                for k in spec.runtimes {
                    if let Some(w) = spec.weights_for(&spec.dir(), *k) {
                        missing.push(w.display().to_string());
                    }
                }
            }
            if explicit {
                anyhow::bail!(
                    "--judge hs1 was requested but its artifacts are missing: {} \
                     — stage models/hs-rerank-1/ (model.onnx + model.onnx.data + \
                     tokenizer.json, plus model.safetensors for the GPU seat), or run with \
                     --judge embedder to score with the configured embedder's cosine",
                    missing.join(", ")
                );
            }
            embedder::status_line(&format!(
                "note: the default judge (hs1) is not staged — missing {}. Falling back to \
                 `--judge embedder` (f2llm cosine). Stage models/hs-rerank-1/ for the \
                 measured-better judge.",
                missing.join(", ")
            ));
            return open_with(Choice::Embedder, false);
        }
    }
    open(choice)
}

/// The hs1 seat served by a daemon.
///
/// Identical ranking to [`CrossEncoder`] — same model, same pair ceremony, and
/// the daemon returns raw logits — but the ~820 ms session load is paid once by
/// the daemon instead of once per `quick` invocation. `load_ms` is therefore 0
/// and `via_daemon` is true, which is what makes the saving visible in
/// `timings_ms` rather than merely claimed.
struct DaemonJudge {
    remote: crate::remote::RemoteScorer,
    /// Artifact identity (`hs-rerank-1:<blake3>:<blake3>`), the same string the
    /// in-process `CrossEncoder` reports. The registry name alone lost which
    /// weights judged, and a model swap is gated on exactly that identity.
    model_id: String,
    truncated: Truncated,
    daemon_ms: u64,
    /// The token limit THIS client resolved, carried so the `Truncated` record
    /// has a real `limit` when the daemon reports a cut. The daemon keeps its
    /// own cap; see the comment in `DaemonJudge::score`.
    limit: usize,
}

impl Scorer for DaemonJudge {
    fn name(&self) -> &str {
        &self.model_id
    }
    fn source(&self) -> &'static str {
        // A logit decided the order, exactly as in-process: the transport must
        // not change what `cosine_source` means.
        "rerank"
    }
    fn score(&mut self, pairs: &[Pair<'_>]) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        // ONE round trip for the whole candidate set, matching the in-process
        // batch. The cross-encoder ceremony ignores `path`, so the pairs reduce
        // to (query + body) on the wire — see `judge::Pair`.
        let query = pairs[0].query.to_string();
        let documents: Vec<String> = pairs.iter().map(|p| p.body.to_string()).collect();
        let t = std::time::Instant::now();
        let scores = self.remote.score(&query, &documents)?;
        self.daemon_ms = t.elapsed().as_millis() as u64;
        // Carry the daemon's cut count into the `Truncated` contract, so
        // `quick::rerank`'s `enforce_truncated` sees it. Leaving this at the
        // default made the daemon the only path where a query longer than the
        // cap was scored at exit 0 with the tail silently dropped.
        //
        // `limit` is the token cap THIS client resolved. In-process it comes
        // from the same policy object the backend uses; here the daemon owns
        // its own cap (it may have been started with a different
        // `--max-tokens`), so the honest number is the client's — which is what
        // the refusal message already qualifies when `via_daemon` is true.
        let cut = self.remote.truncated();
        if cut != self.truncated.count {
            self.truncated = Truncated {
                count: cut,
                limit: self.limit,
                ..self.truncated
            };
        }
        Ok(scores)
    }
    fn truncated(&self) -> Truncated {
        self.truncated
    }
    fn via_daemon(&self) -> bool {
        true
    }
    fn daemon_ms(&self) -> u64 {
        self.daemon_ms
    }
    fn load_ms(&self) -> u64 {
        0
    }
}

/// The hs1 seat answered by a one-shot child (`egr-gpu --oneshot`).
///
/// Identical ranking to [`DaemonJudge`] — same model, same wire, same pair
/// ceremony, because the child runs the daemon's own `score_response` — but
/// the child is spawned by the first `score` and exits after answering, so the
/// load is paid by THIS run. That is the trade: no daemon is left behind, and
/// no burn is linked into the front end.
struct OneshotJudge {
    remote: crate::remote::OneshotScorer,
    /// Artifact identity, for the same reason as [`DaemonJudge::model_id`].
    model_id: String,
    truncated: Truncated,
    /// The token limit THIS client resolved; see `DaemonJudge::limit`.
    limit: usize,
}

impl Scorer for OneshotJudge {
    fn name(&self) -> &str {
        &self.model_id
    }
    fn source(&self) -> &'static str {
        // A logit decided the order, exactly as over the daemon: the transport
        // must not change what `cosine_source` means.
        "rerank"
    }
    fn score(&mut self, pairs: &[Pair<'_>]) -> Result<Vec<f32>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let query = pairs[0].query.to_string();
        let documents: Vec<String> = pairs.iter().map(|p| p.body.to_string()).collect();
        let scores = self.remote.score(&query, &documents)?;
        // Same `Truncated` contract as the daemon arm: the child reports the
        // cut and the client owns the decision to refuse.
        let cut = self.remote.truncated();
        if cut != self.truncated.count {
            self.truncated = Truncated {
                count: cut,
                limit: self.limit,
                ..self.truncated
            };
        }
        Ok(scores)
    }
    fn truncated(&self) -> Truncated {
        self.truncated
    }
    fn load_ms(&self) -> u64 {
        // The child paid it, and it is inside `timings_ms.rerank` because that
        // is when the spawn happened. Reporting it here would claim a cost this
        // process did not pay at load time.
        0
    }
}

pub fn open(choice: Choice) -> Result<Box<dyn Scorer>> {
    match choice {
        Choice::Hs1 => {
            let spec = crate::models::registry::judge_spec();
            // The token cap THIS client resolved. The daemon (or the one-shot
            // child) resolves its own when it loads the scorer, and the two can
            // differ (a daemon started with a different `--max-tokens` keeps
            // it) — which is why the refusal message qualifies the number when
            // the scoring happened elsewhere. Without a value here the
            // `Truncated` record would carry 0 and the message would print a
            // limit no one set.
            let limit = limits::resolve(crate::ceremony::Kind::Judge)?
                .context("hs1 must have a token-limit policy")?
                .token_limit;
            // `identity` hashes the artifacts, so this is also "is hs1
            // staged?". It fails only when the identity anchor is absent —
            // which `open_with` has already turned into the embedder fallback —
            // and it is reported rather than swallowed: an unexplained slow run
            // is worse than a line on the weird path.
            let model_id = match (spec.identity)(spec) {
                Ok((id, _dim)) => id,
                Err(e) => anyhow::bail!(
                    "the judge `{}` cannot be addressed: {e:#} — stage \
                     models/hs-rerank-1/ or run with --judge embedder",
                    spec.name
                ),
            };
            // ROUTE 1 — a daemon, spawned if none answers. It holds the session
            // warm, so the load is paid once for the box instead of once per
            // invocation, and the runtime stays the daemon's decision (GPU when
            // its probe finds an adapter). `--no-daemon` opts out.
            //
            // The spawn is the point (restored 2026-11-26 after one day without
            // it): with no daemon every `quick` costs 5,628-10,494 ms of judge
            // on hs1-Vulkan against 176 ms warm, because nothing stays loaded.
            // `ensure_running` passes `--no-warm`, so this query pays the load
            // itself and the NEXT one is warm.
            let mut daemon_err: Option<String> = None;
            if !crate::remote::disabled() {
                match crate::remote::RemoteScorer::open(&model_id, spec.name) {
                    Ok(remote) => {
                        embedder::status_line(&format!(
                            "judge: {} [{}] (daemon — 0 ms load here)",
                            spec.name,
                            choice.as_str()
                        ));
                        return Ok(Box::new(DaemonJudge {
                            remote,
                            model_id,
                            truncated: Truncated::default(),
                            daemon_ms: 0,
                            limit,
                        }));
                    }
                    Err(e) => {
                        // The weird path, named: a run that silently pays a
                        // child's load would look like a regression against the
                        // daemon numbers.
                        if !crate::commands::quiet() {
                            eprintln!(
                                "judge: no daemon ({}) — one-shot scorer, the load is paid \
                                 by this run",
                                crate::remote::short(&e)
                            );
                        }
                        daemon_err = Some(crate::remote::short(&e));
                    }
                }
            }
            // ROUTE 2 — one request in `egr-gpu --oneshot`: the reliability
            // property. Reached when `--no-daemon` was asked for, or when a
            // daemon could not be started at all (no binary, broken socket
            // dir, a spawn that never answered). `quick` still answers, still
            // without burn in this binary, and pays the load per run.
            let remote = crate::remote::OneshotScorer::open(&model_id, spec.name).map_err(|e| {
                // One sentence per CAUSE: a wrong `EGR_GPU_BIN` breaks both
                // resolvers, and printing the same line twice reads like two
                // bugs (constraint 6 is about silence, not repetition).
                let detail = crate::remote::short(&e);
                let why = match &daemon_err {
                    // Same root cause (a wrong `EGR_GPU_BIN`, a missing binary):
                    // the source already names it, so the context does not.
                    Some(d) if d.contains(&detail) || detail.contains(d.as_str()) => format!(
                        "no daemon could be started and the one-shot scorer failed for {} — \
                         the front end does not link burn, so a scorer must run in `egr-gpu`",
                        spec.name
                    ),
                    Some(d) => format!(
                        "no daemon ({d}) and the one-shot scorer failed for {} — the front \
                         end does not link burn, so a scorer must run in `egr-gpu`",
                        spec.name
                    ),
                    None => format!(
                        "no daemon could be started and the one-shot scorer failed for {} — \
                         the front end does not link burn, so a scorer must run in `egr-gpu`",
                        spec.name
                    ),
                };
                e.context(why)
            })?;
            embedder::status_line(&format!(
                "judge: {} [{}] (one-shot child — slower: the load is paid by every run; \
                 drop --no-daemon or run `egr serve --detach` to keep a daemon warm)",
                spec.name,
                choice.as_str()
            ));
            Ok(Box::new(OneshotJudge {
                remote,
                model_id,
                truncated: Truncated::default(),
                limit,
            }))
        }
        Choice::Embedder => {
            // The SAME constructor `search`/`index` use, so the rollback's
            // ranking is byte-identical to the pre-hs1 behaviour and the
            // daemon path is reused (`truncated`, `via_daemon` come along).
            // No index is involved, so the process's own runtime applies;
            // this is NOT `resolved_embedder()` — a judge fallback must not
            // probe a GPU to rank, and `--judge embedder` is the escape hatch.
            let b = crate::backend::select(None, crate::infer::RuntimeKind::resolved()?)?;
            let (load, load_ms) = (b.load(), b.load_ms());
            Ok(Box::new(CosineJudge {
                emb: Box::new(b),
                load,
                load_ms,
            }))
        }
    }
}

/// The registry's hs1 constructor entry point. It lives here because the
/// tokenizer and the truncation policy are this module's business, while the
/// GRAPH comes through `infer::load_scorer` — so a cross-encoder's
/// `LoadRequest` is assembled in exactly one place.
pub(crate) fn open_cross_encoder(
    spec: &'static crate::models::registry::ModelSpec,
    kind: RuntimeKind,
) -> Result<(Box<dyn Scorer>, LoadTimings)> {
    let ce = CrossEncoder::open(spec, kind)?;
    Ok((Box::new(ce), LoadTimings::default()))
}

#[cfg(test)]
mod tests;
