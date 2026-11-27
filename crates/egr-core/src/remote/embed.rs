//! Client side of `egr serve` (SPEC §7.0): the socket-dressed [`Embedder`] and
//! the deadline that bounds one round trip.
//!
//! **Why an `Embedder` and not a special path.** `search` and `index` already
//! drive everything through the trait (`embed_batch`, `chunk_input`,
//! `query_input`). A daemon-backed implementation of the same trait means the
//! fallback is not a second code path — the only difference is where the
//! floats came from, which is exactly the "invisible in behaviour" requirement.
//! The ceremony is applied *client-side* by `ceremony.rs`, so the §9.1 cache key
//! (blake3 of the embedded string) is identical on both paths; a daemon that
//! decorated text itself would silently miss that cache on every run.
//!
//! Discovery, spawning and lifecycle live in `super::lifecycle`; this module
//! only needs the socket path a `RemoteEmbedder` was connected with.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::ceremony::{Ceremony, Kind};
use crate::embedder::Embedder;
use crate::limits::{self, Truncated};
use crate::proto::{self, EmbedKind, Request, Response};

/// Deadline for one embed round trip: proportional to the payload, with a
/// floor. A liveness bound, not a performance target — but "liveness" has to
/// cover the work the request actually asks for.
///
/// **Why this is no longer a constant.** A fixed 30 s was sized on the *search*
/// path — one ~15-token query, milliseconds — and then applied to `index`,
/// where one `embed_batch` is a whole [`crate::store::VecBatch::MAX`] page: 64
/// chunks × ~700 tokens = **~44,800 tokens**, which at the measured 1,935 tok/s
/// (SPEC §5.4) is **23.2 s** — 77% of the budget with nothing else running. A
/// legal `--chunk-max-chars 20000` page or dense text (~1,500 tokens/chunk) is
/// ~2× that, and on the stated 2-core DDR3 target (~6× slower, so ~139 s per
/// page) *every* index page would exceed the deadline. The constant only
/// looked correct because the reference box was fast and the default chunk cap
/// is small; scale with the payload or the bug comes back on slower hardware.
///
/// The floor is the old constant rather than something smaller on purpose: that
/// 30 s is the measured single-page bound, and a search arriving behind an
/// index page waits for that page in the daemon's serial queue (SPEC §2.1), so
/// shrinking it would newly time out small queries during an index run. This
/// policy never shortens a deadline that works today — it only extends one that
/// cannot.
///
/// The deadline cannot see the queue, so a search behind several queued pages
/// can still exceed it; [`crate::backend::Backend::embed_batch`] is what keeps
/// that from failing the run.
pub(super) fn embed_timeout(texts: &[String]) -> Duration {
    // Test-only seam: force a tiny deadline so a fallback can be observed in
    // milliseconds instead of waiting out a 30 s floor the stub backend
    // answers in microseconds (tests/serve.rs). Inert by construction when
    // the variable is unset — `var_os` returns None and the production
    // formula answers — and never read on any production path.
    if let Some(v) = std::env::var_os("EGR_TEST_EMBED_TIMEOUT_MS") {
        if let Ok(ms) = v.to_string_lossy().parse::<u64>() {
            return Duration::from_millis(ms);
        }
    }
    // Cheap upper bound on tokens: bytes/3 is close for English+code. Only
    // bytes are free here, and over-estimating merely widens the deadline —
    // it can never widen the work.
    let approx_tokens: u64 = texts.iter().map(|t| (t.len() / 3) as u64).sum();
    // 480 tok/s ≈ 4× slower than the measured 1,935 tok/s. A 44,800-token page
    // gets 93 s (4× its measured 23.2 s); a 96,000-token page gets 200 s.
    Duration::from_secs((approx_tokens / 480).max(30))
}

/// A connected daemon, dressed as an `Embedder`.
pub(crate) struct RemoteEmbedder {
    // `pub(super)` rather than private: `super::tests` is a sibling module now
    // that this lived in one file, and it builds instances directly.
    pub(super) socket: PathBuf,
    pub(super) model_id: String,
    pub(super) dim: u32,
    /// The runtime this client resolved for the index it is serving. Sent on
    /// every `Embed` and used for the attach check, because the daemon's
    /// residency key is `(model_id, runtime)`: a burn client must never land on
    /// an ort resident.
    pub(super) runtime: crate::infer::RuntimeKind,
    pub(super) ceremony: Ceremony,
    /// Milliseconds spent inside socket round trips. Reported as
    /// `timings_ms.daemon` (SPEC §7.2) — the number that says the work left
    /// this process.
    pub(super) socket_ms: AtomicU64,
    /// Texts sent. Used by tests and by the failure message; cheap.
    pub(super) sent: AtomicU64,
    /// Texts a daemon reported as cut by ITS token cap (§9.8), summed over
    /// this invocation. The daemon counts per batch; the client accumulates,
    /// because the client is the side that reports `index --json` — a number
    /// that lived only in the daemon would be invisible to every caller.
    pub(super) truncated: AtomicU64,
    /// The client's OWN resolved token limit, for the refusal message only.
    /// Resolved once at [`RemoteEmbedder::connect`], never at message time:
    /// `limits::resolve` reads the environment and can fail, and a failure
    /// swallowed inside a Display path would be exactly the silent failure
    /// the crate forbids. The daemon's real limit may differ (it was started
    /// under a different environment); the refusal says so and names
    /// `egr serve --stop` as the remedy, which is why a mismatch here is a
    /// message, never a wrong vector.
    pub(super) limit: usize,
}

impl RemoteEmbedder {
    /// Connect to `socket` and prove it can serve `model_id` at `dim`.
    ///
    /// "Can serve" is not "is the default". A daemon started on f2llm used to
    /// refuse a gemma client outright because `ping` reported only the model it
    /// was CONFIGURED with, which sent that client to an in-process load
    /// (measured 2,428 ms). The daemon has been multi-model — residency is keyed
    /// `(model_id, runtime)` — so the rule now is what the residency key already
    /// guarantees: attach when the model is either resident or loadable on
    /// demand, and refuse only an id this daemon genuinely cannot serve.
    ///
    /// Mixing models is still impossible, and this is why: the request's
    /// `model_id` IS the artifact hash and the dispatch key, so a resident can
    /// only ever be the model the client asked for. A mismatched attach could
    /// not produce a wrong vector even if this check were absent; it exists so a
    /// socket that genuinely cannot serve the model fails HERE, naming itself,
    /// instead of on the first embed.
    ///
    /// A daemon that predates the `servable` field reports none, and the old
    /// equality rule applies — that is an OLD daemon, whose one model really is
    /// all it can serve, so the strict answer is the true one.
    pub(crate) fn connect(
        socket: &Path,
        model_id: &str,
        dim: u32,
        runtime: crate::infer::RuntimeKind,
    ) -> Result<Self> {
        let mut stream = std::os::unix::net::UnixStream::connect(socket)
            .with_context(|| format!("connect {}", socket.display()))?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let body = proto::encode_request(&Request::Ping);
        proto::write_frame(&mut stream, body.as_bytes())?;
        let reply = proto::read_frame(&mut stream)?;
        match proto::decode_response(&reply)? {
            Response::Ping {
                model_id: theirs,
                dim: their_dim,
                servable,
                residents,
                ..
            } => {
                // Warm already? Say so, once, so a fallback investigation can
                // tell "attached to a loaded model" from "attached and paid a
                // lazy load on the first page". Quiet mode owns the contract.
                if !crate::commands::quiet() && residents.iter().any(|r| r.model_id == model_id) {
                    eprintln!("daemon: attaching to resident {model_id}");
                }
                if servable.is_empty() {
                    // Pre-`servable` daemon: unchanged rule, unchanged message.
                    anyhow::ensure!(
                        theirs == model_id,
                        "socket {} serves model '{theirs}', not '{model_id}'",
                        socket.display()
                    );
                    anyhow::ensure!(
                        their_dim == dim,
                        "socket {} serves dim {their_dim}, expected {dim}",
                        socket.display()
                    );
                } else {
                    // `runtime` is part of the residency key, so a client that
                    // resolved burn must not accept an ort-only entry: the
                    // daemon would have to open a second resident and this check
                    // exists to accept the model, not to promise the engine.
                    let runtime = runtime.as_str();
                    let row = servable
                        .iter()
                        .find(|s| s.model_id == model_id && s.runtime == runtime);
                    let Some(row) = row else {
                        let held: Vec<String> = servable
                            .iter()
                            .map(|s| format!("{} ({})", s.model_id, s.runtime))
                            .collect();
                        anyhow::bail!(
                            "socket {} cannot serve model '{model_id}' on {runtime}; it holds: {}",
                            socket.display(),
                            if held.is_empty() {
                                "nothing".to_string()
                            } else {
                                held.join(", ")
                            }
                        );
                    };
                    // The advertised dim is the model's OWN effective width
                    // (gemma's MRL override is applied by the registry
                    // identity), so this compares like with like — it is not a
                    // restatement of the model equality above.
                    anyhow::ensure!(
                        row.dim == dim,
                        "socket {} serves model '{model_id}' at dim {}, expected {dim}",
                        socket.display(),
                        row.dim
                    );
                }
            }
            Response::Error { message, hint } => {
                anyhow::bail!("daemon refused the connection check: {message} — {hint}")
            }
            other => anyhow::bail!("unexpected ping reply: {other:?}"),
        }
        // Resolve the client's own token limit HERE, once, so it cannot fail
        // (or be silently swallowed) inside `truncated()` on an error path.
        // A bad `EGR_MAX_TOKENS` is refused at connect: the in-process path
        // refuses it at model open, so both arms fail at the same stage.
        let limit = limits::resolve(kind_of(model_id))?
            .map(|l| l.token_limit)
            .unwrap_or(limits::DEFAULT_TOKEN_LIMIT);
        Ok(Self {
            socket: socket.to_path_buf(),
            model_id: model_id.to_string(),
            dim,
            runtime,
            ceremony: Ceremony::from_env(kind_of(model_id)),
            socket_ms: AtomicU64::new(0),
            sent: AtomicU64::new(0),
            truncated: AtomicU64::new(0),
            limit,
        })
    }

    /// Socket round-trip time accumulated over this invocation, in ms.
    pub(crate) fn socket_ms(&self) -> u64 {
        self.socket_ms.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn texts_sent(&self) -> u64 {
        self.sent.load(Ordering::Relaxed)
    }

    pub(crate) fn socket_path(&self) -> &Path {
        &self.socket
    }

    /// The runtime this client resolved for the index it serves. The in-process
    /// fallback inside [`crate::backend`] MUST build with this one, or a page
    /// that missed the daemon's deadline would land in the other vector space.
    pub(crate) fn runtime(&self) -> crate::infer::RuntimeKind {
        self.runtime
    }

    fn round_trip(&self, req: &Request, timeout: Duration) -> Result<Response> {
        let t = std::time::Instant::now();
        let mut stream = std::os::unix::net::UnixStream::connect(&self.socket)
            .with_context(|| format!("connect {}", self.socket.display()))?;
        // One deadline for both directions: a 64-row response has to travel
        // back too, so a write bound shorter than the read bound would be the
        // same bug on the other side of the socket.
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let body = proto::encode_request(req);
        proto::write_frame(&mut stream, body.as_bytes())?;
        let reply = proto::read_frame(&mut stream)?;
        let resp = proto::decode_response(&reply)?;
        self.socket_ms
            .fetch_add(t.elapsed().as_millis() as u64, Ordering::Relaxed);
        Ok(resp)
    }
}

/// Which ceremony template a `model_id` belongs to. The id is the registry's
/// own string (`stub-256`, `f2llm-80m-q8:…`, `gemma-2-q8:…`), so this reads
/// the prefix rather than guessing from flags.
fn kind_of(model_id: &str) -> Kind {
    if model_id.starts_with("f2llm") {
        Kind::F2llm
    } else if model_id.starts_with("gemma") {
        Kind::Gemma
    } else if model_id.starts_with("potion") {
        // A STATIC filter: raw both ways, so the client-side ceremony is the
        // identity here too (and it must match the daemon's registry entry, or
        // the same text would be embedded differently on the two arms).
        Kind::Static
    } else {
        Kind::Stub
    }
}

impl Embedder for RemoteEmbedder {
    fn dim(&self) -> u32 {
        self.dim
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn truncated(&self) -> Truncated {
        // The daemon reports a count, not the `slots`/`first_row` detail —
        // the client did not tokenize anything and inventing those fields
        // would be a fiction. `limit` comes from the limit resolved at
        // connect (see the field's comment).
        Truncated {
            count: self.truncated.load(Ordering::Relaxed),
            limit: self.limit,
            ..Truncated::default()
        }
    }
    fn via_daemon(&self) -> bool {
        true
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        // Client-side ceremony: identical to the in-process backend's, so the
        // §9.1 cache key (blake3 of this exact string) matches either way.
        self.ceremony.document(path, body)
    }
    fn query_input(&self, query: &str) -> String {
        self.ceremony.query(query)
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // `kind` travels for validation/diagnostics only; the ceremony is
        // already in `texts` (see the module docs).
        let kind = if self.ceremony_is_query(texts) {
            EmbedKind::Query
        } else {
            EmbedKind::Document
        };
        self.sent.fetch_add(texts.len() as u64, Ordering::Relaxed);
        let timeout = embed_timeout(texts);
        match self.round_trip(
            &Request::Embed {
                texts: texts.to_vec(),
                kind,
                model_id: Some(self.model_id.clone()),
                // The daemon keys residency on (model_id, runtime), so a burn
                // client must not land on an ort resident. This is the runtime
                // the INDEX resolved, not a re-read of the environment: an
                // existing index's recorded runtime is the authority even when
                // the env says otherwise (which the command layer refuses first).
                runtime: Some(self.runtime.as_str().to_string()),
            },
            timeout,
        )? {
            Response::Embed {
                vectors,
                dim,
                truncated,
            } => {
                anyhow::ensure!(
                    dim == self.dim,
                    "daemon answered dim {dim}, expected {}",
                    self.dim
                );
                // §9.8: the daemon only reports; the policy is applied by the
                // caller through `limits::enforce`, which reads this counter.
                // Accumulate BEFORE returning, so the count is visible even
                // when a later validation in this arm fails.
                self.truncated.fetch_add(truncated, Ordering::Relaxed);
                anyhow::ensure!(
                    vectors.len() == texts.len(),
                    "daemon answered {} vectors for {} texts",
                    vectors.len(),
                    texts.len()
                );
                for (i, v) in vectors.iter().enumerate() {
                    anyhow::ensure!(
                        v.len() == self.dim as usize,
                        "vector {i} has {} components, expected {}",
                        v.len(),
                        self.dim
                    );
                }
                Ok(vectors)
            }
            Response::Error { message, hint } => {
                anyhow::bail!("daemon refused the embed request: {message} — {hint}")
            }
            other => anyhow::bail!("unexpected embed reply: {other:?}"),
        }
    }
}

impl RemoteEmbedder {
    /// The only caller that embeds a single query is `cmd_search`, which always
    /// passes exactly one text produced by `query_input`. Indexing always sends
    /// documents. Distinguishing them lets the daemon log/route correctly
    /// without the client threading a `kind` argument through the trait.
    pub(super) fn ceremony_is_query(&self, texts: &[String]) -> bool {
        texts.len() == 1 && self.ceremony.is_query(&texts[0])
    }
}
