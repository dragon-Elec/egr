//! The client half of `egr-gpu --oneshot` — the judge's fallback when no daemon
//! can be started at all.
//!
//! The wire is `egr-proto` frames over the child's stdin/stdout: the same
//! `Request::Score` / `Response::Score` a daemon would answer, so the child
//! reuses `daemon::oneshot`'s serving loop and the two paths cannot disagree
//! about the ceremony or the truncation report.
//!
//! Why a process instead of the old in-process load: the front end does not
//! link burn (docs/ARCH-BUILD.md), and an unlinked backend cannot build the GPU
//! judge. Spawning `egr-gpu` keeps the shipped fast path (burn/Vulkan) available
//! on a box where nobody started a daemon, without putting 179 MB of CubeCL into
//! every `egr` invocation.
//!
//! The cost is the load, paid per invocation: hs1 measures 1,126-1,576 ms on
//! Vulkan plus its first forward. That is the reason this is a fallback and not
//! the default — a live daemon answers warm.

use anyhow::{Context, Result};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use crate::proto::{self, Request, Response};

/// Deadline for one child: load + forward. Deliberately generous — the first
/// forward after a cold load measured 5,024 ms on a contended card, and the
/// slowest legitimate path is a cold Vulkan compile — but bounded, because a
/// wedged child must surface as an error, not as a `quick` that never returns.
const TIMEOUT: Duration = Duration::from_secs(120);

/// A scorer that lives for exactly one request, in a child process.
pub(crate) struct OneshotScorer {
    bin: PathBuf,
    model_id: String,
    name: &'static str,
    /// Pairs the child's token cap cut, accumulated across calls — the same
    /// contract `RemoteScorer` carries, because `quick` reports one number.
    truncated: u64,
}

impl OneshotScorer {
    /// Bind to the `egr-gpu` binary. Cheap and non-blocking: the child is
    /// spawned by the first `score`, so a run whose rerank never happens pays
    /// nothing.
    pub(crate) fn open(model_id: &str, name: &'static str) -> Result<Self> {
        Ok(Self {
            // LENIENT resolution: this is the last resort, and it replaced an
            // in-process load that never consulted `EGR_GPU_BIN`. See
            // `daemon::binary::path_fallback`.
            bin: crate::daemon::binary::path_fallback()?,
            model_id: model_id.to_string(),
            name,
            truncated: 0,
        })
    }

    pub(crate) fn truncated(&self) -> u64 {
        self.truncated
    }

    /// One round trip to a fresh child. The request is the same one a daemon
    /// would receive, raw text and all: the child applies the pair ceremony,
    /// exactly as the daemon does.
    pub(crate) fn score(&mut self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let mut child = Command::new(&self.bin)
            .arg("--oneshot")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // stderr is INHERITED: the child is the only place a burn/Wgpu
            // refusal is explained, and swallowing it would turn "no Vulkan
            // adapter" into a silent failure with a dead pipe.
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawn {} --oneshot", self.bin.display()))?;

        let body = proto::encode_request(&Request::Score {
            query: query.to_string(),
            documents: documents.to_vec(),
            model_id: Some(self.model_id.clone()),
            // `None` unless the user pinned one: the CHILD owns the judge-seat
            // resolution (GPU when its probe finds an adapter, else ort), so a
            // parent-side answer here would either pin a downgrade or pay a wgpu
            // instance per `quick` to recompute it.
            runtime: crate::infer::judge_request_runtime(),
        });
        let mut stdin = child.stdin.take().context("child stdin")?;
        if let Err(e) = proto::write_frame(&mut stdin, body.as_bytes()) {
            reap(&mut child, true);
            return Err(e).context("send the score request to the one-shot scorer");
        }
        // Close the pipe: the child reads one frame and exits, and leaving the
        // write end open would let a confused child wait on it.
        drop(stdin);

        let mut stdout = child.stdout.take().context("child stdout")?;
        // The read runs on a thread only so the deadline can kill the child;
        // the pipe has no timeout of its own.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let got = proto::read_frame(&mut stdout);
            let sent = tx.send(got);
            if sent.is_err() {
                // The parent gave up on the deadline. Say so once: an
                // unexplained "did not answer" is the failure this branch
                // exists to make legible.
                eprintln!("judge: one-shot scorer answered after its deadline — reply discarded");
            }
        });
        let frame = match rx.recv_timeout(TIMEOUT) {
            Ok(Ok(frame)) => frame,
            Ok(Err(e)) => {
                reap(&mut child, false);
                return Err(e).with_context(|| {
                    format!(
                        "the one-shot scorer ({}) died before answering — its stderr is above",
                        self.bin.display()
                    )
                });
            }
            Err(_) => {
                reap(&mut child, true);
                anyhow::bail!(
                    "the one-shot scorer did not answer within {}s — killed; \
                     re-run, and if it repeats check `egr status` for a daemon that can \
                     serve the judge instead",
                    TIMEOUT.as_secs()
                );
            }
        };
        reap(&mut child, false);
        match proto::decode_response(&frame)? {
            Response::Score { scores, truncated } => {
                anyhow::ensure!(
                    scores.len() == documents.len(),
                    "one-shot scorer `{}` returned {} logits for {} documents",
                    self.name,
                    scores.len(),
                    documents.len()
                );
                self.truncated = self.truncated.saturating_add(truncated);
                Ok(scores)
            }
            Response::Error { message, hint } => {
                // Same split the daemon client makes: a permanent refusal
                // carries the remedy, which the JSON `hint` field shows from
                // the class map; a transient one is advice, shown here.
                anyhow::bail!("one-shot scorer refused the request: {message} ({hint})")
            }
            other => anyhow::bail!("unexpected reply from the one-shot scorer: {other:?}"),
        }
    }
}

/// Reap the child, naming a failure instead of dropping it (constraint 6).
/// `killed` says whether this call already sent the signal, so a child that
/// exited by our hand is not reported as a crash.
fn reap(child: &mut Child, killed: bool) {
    if killed {
        if let Err(e) = child.kill() {
            // Already gone is the common case (it exited between the deadline
            // and the kill) and is not worth a line; anything else is.
            if e.kind() != std::io::ErrorKind::InvalidInput {
                eprintln!("judge: could not kill the one-shot scorer: {e}");
            }
        }
    }
    match child.wait() {
        Ok(status) if killed || status.success() => {}
        Ok(status) => eprintln!("judge: the one-shot scorer exited {status}"),
        Err(e) => eprintln!("judge: could not reap the one-shot scorer: {e}"),
    }
}
