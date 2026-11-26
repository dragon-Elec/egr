//! The daemon's cross-encoder seat.
//!
//! `quick` used to open the hs1 session in-process on EVERY invocation and pay
//! ~820 ms of load before the first pair was scored. That cost is visible in
//! `timings_ms.judge_load` on every run, and it is paid by people running one
//! `quick` over one tree.
//!
//! The alternative the embedder already uses is a daemon: load once, keep the
//! session warm, serve whoever asks. This is the same client shape for a
//! SCORER — deliberately a separate type from [`RemoteEmbedder`], because the
//! two capabilities answer different questions and mixing them is how a score
//! would end up in `vectors.bin`.
//!
//! ## Failure policy: fall back, never fabricate
//!
//! Every error here means "no daemon answered", and the caller's response is to
//! run in-process — which is what it already did before this type existed. So a
//! dead socket, a refusal, a daemon built without the scorer, or a version
//! mismatch all cost the ~820 ms load and nothing else. A `Score` reply that
//! carries the wrong number of logits is NOT degraded into something plausible:
//! it is an error, because ranking by a short or shuffled vector would be a
//! silently wrong order.

use anyhow::{Context, Result};
use std::path::PathBuf;
use std::time::Duration;

use crate::proto::{self, Request, Response};

/// A scorer that lives in a daemon.
pub(crate) struct RemoteScorer {
    model_id: String,
    name: &'static str,
    socket: PathBuf,
    /// Pairs the daemon's token cap cut, accumulated across every call.
    ///
    /// The daemon REPORTS loss and keeps serving (same policy split as
    /// `Embed`: only the client knows whether these texts were a query or a
    /// chunk), so the count has to cross the wire into something the caller
    /// can read. Dropping it made the daemon path the one place where an
    /// oversized query still ranked at exit 0 while the in-process path
    /// refused with the arithmetic — measured: a 3,000-word query returned 3
    /// results through the daemon and exit 1 in-process.
    truncated: u64,
}

/// Turn a transport symptom into the diagnosis.
///
/// `read frame length: Connection reset by peer (os error 104)` names the wire,
/// not the cause, and its hint (`--no-daemon`) used to lead straight into the
/// exit-101 panic of the bug this fixes (REPORT-T4 §2.1). So: check whether the
/// daemon is still there, and when it is gone say so with the log path and its
/// last line — the panic or refusal that actually killed it.
///
/// Bounded: one `connect` on the already-resolved socket, then a tail read. A
/// live daemon that dropped the connection keeps the plain error, with the
/// distinction stated, because "the daemon died" would be false there.
fn daemon_death(e: anyhow::Error, socket: &std::path::Path) -> anyhow::Error {
    // A connect that succeeds means the listener is still up: the request was
    // dropped, not the daemon. (The accept loop handles one connection at a
    // time, so a reset here is also how a wedged worker looks.)
    let alive = std::os::unix::net::UnixStream::connect(socket).is_ok();
    if alive {
        // Still listening: a dropped connection or a read timeout, NOT a death.
        // Saying "it died" here would be the same class of lie in the other
        // direction.
        return e.context(format!(
            "the daemon at {} is still listening but did not answer this score request \
             (dropped connection or timeout)",
            socket.display()
        ));
    }
    let log = crate::daemon::socket::log_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "(no log path)".to_string());
    let last = last_log_line().unwrap_or_else(|| "(log is empty)".to_string());
    e.context(format!(
        "the daemon exited while scoring — log {log}, last line: {last}"
    ))
}

/// The last non-empty line of the serve log, bounded to the file's final 16 KB
/// (a daemon that has been up for hours can have a large log, and this runs on
/// an error path).
fn last_log_line() -> Option<String> {
    let path = crate::daemon::socket::log_path().ok()?;
    last_line_of(&path)
}

/// The path-taking half, so the tail read is testable without an `EGR_SOCKET`
/// or a state dir.
fn last_line_of(path: &std::path::Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let start = len.saturating_sub(16 * 1024);
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = String::new();
    f.read_to_string(&mut buf).ok()?;
    buf.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|l| l.chars().take(400).collect())
}

impl RemoteScorer {
    /// Pairs the daemon's token cap cut so far. The caller owns the policy
    /// (`limits::enforce_truncated`), exactly as `RemoteEmbedder` does — this
    /// only makes the number observable.
    pub(crate) fn truncated(&self) -> u64 {
        self.truncated
    }

    /// Connect to a daemon that can score as `model_id`, spawning one if none
    /// answers.
    ///
    /// `--no-daemon`/`EGR_NO_DAEMON` is the caller's decision, not this type's:
    /// `judge::open_with` checks it and never gets here. Keeping the check in
    /// one place means the two seats cannot disagree about whether a daemon is
    /// allowed.
    pub(crate) fn open(model_id: &str, name: &'static str) -> Result<Self> {
        // The SAME resolver the embedder uses (`--socket` flag, else
        // `EGR_SOCKET`, else the default). This used to be `resolve(None)`,
        // which ignored the override entirely: measured 2026-11-24 with a
        // warmed daemon on `EGR_SOCKET=/tmp/opencode/probe.sock`, `quick`
        // scored through a SECOND daemon spawned on the default path (the
        // named one reported `requests_served: 0`), i.e. two daemons and two
        // copies of the models for one query — the accident constraint 1
        // forbids.
        let socket =
            crate::daemon::socket::resolve(crate::backend::socket_override(None).as_deref())?;
        // Reuse the embedder's spawn path so the daemon is started exactly one
        // way (idle timeout, detach, log file) rather than a second time with
        // subtly different flags. Spawning is what keeps the second query
        // warm; `judge::open` falls back to a one-shot child only when this
        // cannot happen.
        super::lifecycle::ensure_running(&socket)?;
        Ok(Self {
            model_id: model_id.to_string(),
            name,
            socket,
            truncated: 0,
        })
    }

    /// One `Score` round trip. The caller passes the already-ceremonied texts
    /// (see `proto`: the daemon never applies a ceremony).
    pub(crate) fn score(&mut self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        // Generous relative to a 4 s batch but bounded: a wedged daemon must
        // surface as an error the caller can fall back from, not a hang. The
        // brief's own rule — a socket read with no writer is never "slow".
        let timeout = Duration::from_secs(30 + 2 * documents.len() as u64);
        let mut stream = std::os::unix::net::UnixStream::connect(&self.socket)
            .with_context(|| format!("connect {}", self.socket.display()))?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let body = proto::encode_request(&Request::Score {
            query: query.to_string(),
            documents: documents.to_vec(),
            model_id: Some(self.model_id.clone()),
            // A scorer is a model like any other: the daemon keys residency on
            // (model_id, runtime), so a burn judge must not land on an ort one.
            //
            // `None` is the default and it means "your judge default, decided
            // by the box that owns the GPU" — the daemon resolves it with
            // `RuntimeKind::resolved_judge`, and a client that probed here
            // would pay a wgpu instance on every `quick` run to answer a
            // question the daemon already owns. An explicit
            // `--infer-runtime`/`EGR_INFER_RUNTIME` is sent verbatim, so a pin
            // (or a typo, which the daemon refuses by name) still decides.
            runtime: crate::infer::judge_request_runtime(),
        });
        // Both directions are wrapped: a daemon that panicked mid-request dies
        // either before the write (EPIPE) or before the reply (ECONNRESET), and
        // both used to surface as the transport symptom alone.
        proto::write_frame(&mut stream, body.as_bytes())
            .map_err(|e| daemon_death(e, &self.socket))?;
        let reply = proto::read_frame(&mut stream).map_err(|e| daemon_death(e, &self.socket))?;
        match proto::decode_response(&reply)? {
            Response::Score { scores, truncated } => {
                anyhow::ensure!(
                    scores.len() == documents.len(),
                    "daemon scored `{}` returned {} logits for {} documents",
                    self.name,
                    scores.len(),
                    documents.len()
                );
                // Accumulate BEFORE returning so the count survives a later
                // validation failure in this arm. `saturating_add` because a
                // wrapped counter would read as "nothing was cut" — the exact
                // silent success this counter exists to prevent.
                self.truncated = self.truncated.saturating_add(truncated);
                Ok(scores)
            }
            Response::Error { message, hint } => {
                // Two shapes, and the difference decides the client's advice.
                // A TRANSIENT refusal (busy, artifacts just staged) can be
                // retried, or answered by a one-shot scorer; a PERMANENT one (no
                // adapter, no GPU backend) fails identically there, so "retry;
                // --no-daemon" would send the caller into the worse failure
                // (T4 §2.1). The daemon states which via the hint it sends —
                // `worker.rs` passes the transient string, and
                // `residents::permanent_hint` the remedy.
                if hint.contains("one-shot scorer") {
                    // Transient: the daemon's own advice ("the client falls
                    // back to a one-shot scorer") is the actionable half, so it
                    // rides in the message where a human reading stderr sees it.
                    anyhow::bail!("daemon refused the score request: {message} ({hint})")
                }
                // Permanent: the message already names the cause, and the JSON
                // `hint` field carries the remedy from the class map. Appending
                // it here printed it twice (measured 2026-11-25).
                anyhow::bail!("daemon refused the score request — permanent: {message}")
            }
            other => anyhow::bail!("unexpected reply to a score request: {other:?}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::last_line_of;
    /// The tail read must return the last non-empty line, not the whole file —
    /// the envelope carries one line and a daemon that has been up for hours
    /// would otherwise put megabytes into a JSON `message`.
    #[test]
    fn last_log_line_takes_the_final_non_empty_line() {
        let dir = std::env::temp_dir().join(format!(
            "egr-score-tail-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("serve.log");
        std::fs::write(&path, "first line\n\npanicked at cubecl\n\n").expect("write log");
        assert_eq!(last_line_of(&path).as_deref(), Some("panicked at cubecl"));
        // Absent file: `None`, so the envelope says "(log is empty)" rather
        // than panicking on an error path.
        assert_eq!(last_line_of(&dir.join("missing.log")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
