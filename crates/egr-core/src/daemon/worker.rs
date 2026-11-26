//! The daemon's single embedding worker.
//!
//! **One serial queue, one session, all cores per call** — SPEC §2.1 measured
//! this as the fast shape: 2 threads cost **0.76×** throughput and +131 MB RSS,
//! 4 threads 0.75× and +267 MB, and batching independent requests 0.58×. Each
//! call already saturates the cores through ORT intra-op threading, so
//! concurrency is pure overhead here. Nothing in this module may grow a pool or
//! a batcher without a measurement that contradicts those numbers.
//!
//! The worker owns the ONLY `Embedder` in the process. It caches nothing: a job
//! is a stream, some texts and a kind; the response goes back on the requesting
//! connection and the job is dropped. That is what keeps RSS flat.

use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use crate::embedder::Embedder;
use crate::limits;
use crate::proto::{self, Response};

/// What one queued request wants done. The response travels back on the same
/// connection the request arrived on, so there is no client table to leak.
#[derive(Debug)]
pub(super) enum Task {
    Embed {
        texts: Vec<String>,
        /// The client's model identity; `None` means "this daemon's default".
        model_id: Option<String>,
        /// Which backend the client wants. Part of the residency key, so the
        /// same weights can be resident on ort and burn at once. `None` means
        /// "this build's default", which is what a client that predates the
        /// field sends.
        runtime: Option<String>,
    },
    /// A rerank: one query, many documents, ONE scalar per document.
    Score {
        query: String,
        documents: Vec<String>,
        /// Which scorer the caller wants. `None` means "the daemon's default",
        /// which is refused for scoring — a judge is never the index embedder,
        /// so there is no sensible default to guess (see `Residents`).
        model_id: Option<String>,
        runtime: Option<String>,
    },
}

pub(super) struct Job {
    pub stream: std::os::unix::net::UnixStream,
    pub task: Task,
}

/// Everything the worker needs that is shared with the listener thread.
pub(super) struct Worker {
    /// What is loaded, and what can be loaded on demand. Replaces the single
    /// eager `Box<dyn Embedder>`: one socket now serves many models across
    /// both runtimes, and a model appears only when a request asks for it.
    pub residents: super::residents::Residents,
    /// `Duration::ZERO` means "never expire". Applied PER MODEL (see
    /// `Residents::evict_idle`), not to the daemon as a whole: a bulk index run
    /// must not evict the judge a rerank is about to need.
    pub idle: Duration,
    /// Set by `shutdown` requests; the worker is the only reader that acts.
    pub shutdown: Arc<AtomicBool>,
    /// Embed requests completed. The only counter in the daemon.
    pub served: Arc<AtomicU64>,
    /// Set immediately BEFORE the wake connect, so the listener can tell "a
    /// client connected and said nothing" from "the worker has finished".
    ///
    /// This ordering is the whole shutdown handshake: the listen loop is blocked
    /// in `accept()`, so the only way to reach it is a connection; the worker
    /// queues one and the loop must know whether that arrival means "stop".
    /// Sending the reason first and flagging after is a race — the listener can
    /// accept the wake connection and look for the reason before it exists,
    /// then block forever (observed: an idle daemon that outlived its timeout
    /// indefinitely). Flag first, connect second, reason third.
    pub worker_done: Arc<AtomicBool>,
    pub socket: std::path::PathBuf,
    /// The (dev, ino) of the socket node THIS daemon bound, captured at bind
    /// time. `is_orphaned` compares it against the path on every tick so a
    /// daemon whose node was unlinked underneath it dies loudly instead of
    /// squatting on an unreachable listener.
    pub bound_id: Option<(u64, u64)>,
    /// A real daemon (spawned from `server::serve`) sets this, and its worker
    /// EXITS THE PROCESS on orphan detection: the listener is wedged in
    /// `accept()` on a node no client can name, and nothing another thread
    /// does — including the usual wake connect, which would only rattle the
    /// impostor — can unblock it. The exit is the loud end. In-process runs
    /// (unit tests) clear the flag and observe `Stop::Orphaned` instead.
    pub self_exit: bool,
}

/// How often the worker looks up from an empty queue.
///
/// Two real purposes, no busy-wait: (a) notice SIGTERM/SIGINT within 250 ms —
/// a std signal handler can only set a flag, it cannot wake a condition
/// variable; (b) re-check the idle deadline. Work itself is never delayed: the
/// accept thread pushes directly into the channel, which wakes `recv_timeout`
/// immediately.
const TICK: Duration = Duration::from_millis(250);

/// Exit reason, logged by the caller so a stopped daemon is never a silent one.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Stop {
    Idle,
    Signal,
    Requested,
    ChannelClosed,
    /// The socket path no longer names the inode this daemon bound: another
    /// process unlinked our node (the loser of a stale-removal race, or a
    /// hand-rolled `rm`). Nobody can reach us, so exiting frees ~350 MB and
    /// the path belongs to whoever replaced it.
    Orphaned,
}

impl Stop {
    pub(super) fn reason(&self) -> &'static str {
        match self {
            Stop::Idle => "idle timeout",
            Stop::Signal => "signal",
            Stop::Requested => "shutdown request",
            Stop::ChannelClosed => "listener closed",
            Stop::Orphaned => "socket path replaced",
        }
    }
}

/// How often the worker re-checks that the socket path still names the inode
/// this daemon bound, by default. Piggybacked on the queue's existing 250 ms
/// tick, so no new thread, timer or busy loop — just a rate limiter over one
/// `stat(2)` of the socket node. `EGR_TEST_ORPHAN_CHECK_MS` shrinks it for
/// tests (same seam style as `EGR_TEST_EMBED_TIMEOUT_MS`); production never
/// sets it.
const ORPHAN_CHECK_EVERY: Duration = Duration::from_secs(1);

fn orphan_check_every() -> Duration {
    std::env::var("EGR_TEST_ORPHAN_CHECK_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map_or(ORPHAN_CHECK_EVERY, Duration::from_millis)
}

/// True when the socket path no longer names the inode this daemon bound —
/// the state a lost stale-removal race leaves behind: the "winner" listens on
/// its own fresh node while this daemon keeps a live socket nobody can name,
/// invisible to `--stop` and unreachable by any client (observed 2026-11-15:
/// both processes showed LISTEN on one path string with distinct inodes, the
/// unreachable one holding ~695 MB). Only an inode comparison can tell the
/// two apart, which is why it is done here rather than by connect-probing
/// our own socket.
///
/// A missing node is deliberately NOT an orphan verdict: the daemon's own
/// shutdown unlinks the node, and treating absence as loss would make a
/// routine `--stop` race its own cleanup. Only a *replacement* inode is.
fn is_orphaned(socket: &std::path::Path, bound_id: Option<(u64, u64)>) -> bool {
    let Some(bound) = bound_id else {
        return false; // nothing captured at bind: nothing to compare
    };
    match std::fs::metadata(socket) {
        // Some inode answers to our path. Any replacement — socket or file —
        // has a different (dev, ino); our own node compares equal.
        Ok(md) => inode_of(&md) != bound,
        Err(_) => false,
    }
}

fn inode_of(md: &std::fs::Metadata) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (md.dev(), md.ino())
}

/// Drain `rx` until shutdown, idle expiry or the listener going away.
///
/// **Shutdown drains the queue.** A client that already handed off work gets
/// its answer; the daemon stops accepting new work immediately (the listener
/// loop sees the flag) but finishes what it accepted. Aborting instead would
/// turn a concurrent `--stop` into a failed request for an unrelated caller.
///
/// **Signals do not drain.** SIGTERM/SIGINT mean "stop now": the in-flight call
/// finishes (killing mid-inference is not safe in ORT) and queued requests are
/// dropped, so their clients fall back in-process — which is why that fallback
/// exists.
pub(super) fn run(rx: Receiver<Job>, mut w: Worker) -> Stop {
    let orphan_every = orphan_check_every();
    let mut last_activity = Instant::now();
    let mut last_orphan_check = Instant::now();
    let mut requested = false;
    let stop = loop {
        if super::lifecycle::signalled() {
            break Stop::Signal;
        }
        // Orphan self-check: often enough that a squatting daemon dies within
        // ~1 s of losing its path, cheap enough (one stat) to be noise.
        if last_orphan_check.elapsed() >= orphan_every {
            last_orphan_check = Instant::now();
            if is_orphaned(&w.socket, w.bound_id) {
                break Stop::Orphaned;
            }
        }
        requested |= w.shutdown.load(Ordering::Relaxed);
        let wait = if requested {
            // Waiting for the listener to drop the sender; a short poll keeps
            // the drain prompt without spinning a core.
            Duration::from_millis(2)
        } else if w.idle.is_zero() {
            TICK
        } else {
            // Wake at least every TICK, and earlier when the idle deadline is
            // closer than that.
            w.idle
                .saturating_sub(last_activity.elapsed())
                .clamp(Duration::from_millis(1), TICK)
        };
        match rx.recv_timeout(wait) {
            Ok(job) => {
                last_activity = Instant::now();
                dispatch(&mut w.residents, job, &w.served);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                // Re-read the flag: the listener sets it and drops the sender in
                // the same breath, so the cached `requested` can be one loop
                // behind and the log would claim "listener closed" for a
                // deliberate `--stop`. The reason is telemetry that must not
                // lie.
                break if requested || w.shutdown.load(Ordering::Relaxed) {
                    Stop::Requested
                } else {
                    Stop::ChannelClosed
                };
            }
        }
        if !requested && !w.idle.is_zero() && last_activity.elapsed() >= w.idle {
            break Stop::Idle;
        }
        // Per-model eviction, on the same 250 ms tick — no new thread, no timer.
        // Only between jobs, so nothing in flight holds a reference into the
        // map being pruned. A drop is logged: it turns a warm model cold, and
        // the next caller pays ~600 ms for it, which must not be a mystery.
        if !w.idle.is_zero() {
            for label in w.residents.evict_idle(w.idle) {
                eprintln!("serve: evicted idle {label}");
            }
        }
    };
    // Order matters (see `worker_done`): flag, then connect, then return so the
    // caller can send the reason. The listener checks the flag as soon as
    // `accept` hands it our connection.
    if stop == Stop::Orphaned && w.self_exit {
        // The orphan exit. LOUD and immediate: the impostor owns the path,
        // our own node is unnameable, a blocked `accept()` on it cannot be
        // interrupted by anything this process can do to itself, and every
        // second spent here is ~350 MB stranded (12:20 observation, 2026-11-15:
        // ~695 MB). Any client mid-flight on a pre-unlink connection gets a
        // closed socket and falls back in-process — the same recovery as a
        // daemon killed under them, which is what just happened.
        eprintln!(
            "serve: socket path {} was replaced — this daemon's node was unlinked; exiting",
            w.socket.display()
        );
        super::lifecycle::flush_stderr();
        std::process::exit(0);
    }
    w.worker_done.store(true, Ordering::SeqCst);
    if let Err(e) = wake(&w.socket) {
        // No client can reach us either (that is why the connect failed), so
        // there is nobody to answer and nothing left to clean up. Exiting
        // without destructors is the only alternative to hanging forever on a
        // blind accept(); say so before going.
        eprintln!("serve: cannot interrupt accept ({}); exiting", short(&e));
        super::lifecycle::flush_stderr();
        std::process::exit(0);
    }
    stop
}

/// One queued task, one reply. Never panics a thread on a model error: the
/// client gets a structured refusal and falls back in-process, which is
/// strictly better than a dead daemon.
fn dispatch(residents: &mut super::residents::Residents, job: Job, served: &AtomicU64) {
    let resp = match job.task {
        Task::Embed {
            texts,
            model_id,
            runtime,
        } => {
            // The embedder is resolved lazily, so this is where a cold load
            // happens. A load failure is answered, not fatal: the client
            // falls back in-process, exactly as it does when no daemon runs.
            match residents.embedder_of_request(model_id.as_deref(), runtime.as_deref()) {
                Ok(emb) => embed_response(emb.as_mut(), &texts),
                // Two shapes, because the truth differs. A TRANSIENT failure
                // (busy, timed out, artifacts just staged) really does fall
                // back in-process, and saying so is useful. A PERMANENT one
                // (no GPU backend, unknown id, unsupported runtime) fails the same
                // way in-process, so promising a fallback would be false and
                // "retry" would waste the user's time.
                Err(e) if super::residents::is_transient(&e) => Response::error(
                    format!("{e:#}"),
                    "the daemon could not open an embedder; the client falls back \
                     in-process",
                ),
                // The message already names the fix (rebuild with the feature,
                // ask for a supported runtime). No hint: `Response::error`
                // substitutes the generic transient hint when this is empty, so
                // we pass the actionable text as the hint instead.
                Err(e) => Response::error(
                    format!("{e:#}"),
                    super::residents::permanent_hint(&e)
                        .unwrap_or("this refusal will not change by retrying"),
                ),
            }
        }
        Task::Score {
            query,
            documents,
            model_id,
            runtime,
        } => match residents.scorer_request(model_id.as_deref(), runtime.as_deref()) {
            Ok(scorer) => score_response(scorer.as_mut(), &query, &documents),
            Err(e) if super::residents::is_transient(&e) => Response::error(
                format!("{e:#}"),
                "the client falls back to a one-shot scorer for this run",
            ),
            Err(e) => Response::error(
                format!("{e:#}"),
                super::residents::permanent_hint(&e)
                    .unwrap_or("this refusal will not change by retrying"),
            ),
        },
    };
    if matches!(resp, Response::Embed { .. } | Response::Score { .. }) {
        served.fetch_add(1, Ordering::Relaxed);
    }
    if let Err(e) = reply(job.stream, &resp) {
        // The client may legitimately hang up (Ctrl-C). Log, never panic: one
        // aborted caller must not take the daemon down for everyone else.
        eprintln!("serve: could not send reply: {e:#}");
    }
}

fn embed_response(emb: &mut dyn Embedder, texts: &[String]) -> Response {
    let dim = emb.dim();
    // §9.8: the daemon REPORTS loss and keeps serving; the client owns the
    // policy (refuse unless --allow-truncation), because only the client knows
    // whether these texts were a query or indexed chunks. Enforcing here would
    // make one lossy request fail every other caller queued behind it.
    let since = limits::mark(&*emb);
    match emb.embed_batch(texts) {
        Ok(vectors) if vectors.len() == texts.len() => {
            let truncated = emb.truncated().count.saturating_sub(since);
            Response::Embed {
                vectors,
                dim,
                truncated,
            }
        }
        Ok(vectors) => Response::error(
            format!(
                "daemon produced {} vectors for {} texts — refusing to answer with a \
                 mismatched batch",
                vectors.len(),
                texts.len()
            ),
            "retry; if this repeats, report the binary version and request size",
        ),
        Err(e) => Response::error(
            format!("{e:#}"),
            "the daemon could not embed; the client falls back in-process",
        ),
    }
}

/// One scoring call, one reply.
///
/// The scorer is `judge::Scorer`, not the bare graph: the ceremony, the
/// tokenizer and the truncation policy all live in that object, so the daemon
/// applies exactly the pair template the in-process path does. The wire carries
/// RAW query/document text and the daemon builds the pairs — one implementation
/// of "what the judge reads", not two that can drift.
pub(super) fn score_response(
    scorer: &mut dyn crate::judge::Scorer,
    query: &str,
    documents: &[String],
) -> Response {
    // Taken before the call so the reply can carry what THIS request lost: the
    // scorer is a long-lived resident, so a lifetime total would make one
    // oversized query poison every later caller.
    let since = scorer.truncated().count;
    let pairs: Vec<crate::judge::Pair<'_>> = documents
        .iter()
        .map(|body| crate::judge::Pair {
            query,
            // hs1's ceremony is `Kind::Judge`, whose pair template has no
            // document prefix, so there is nothing for a path to decorate.
            path: "",
            body,
        })
        .collect();
    match scorer.score(&pairs) {
        Ok(scores) if scores.len() == documents.len() => Response::Score {
            scores,
            // PER-REQUEST delta, not the resident's lifetime total.
            // `embed_response` subtracts `since` for exactly this reason.
            truncated: scorer.truncated().count.saturating_sub(since),
        },
        Ok(scores) => Response::error(
            format!(
                "daemon produced {} scores for {} documents — refusing to answer with a \
                 mismatched batch",
                scores.len(),
                documents.len()
            ),
            "retry; if this repeats, report the binary version and request size",
        ),
        Err(e) => Response::error(
            format!("{e:#}"),
            "the scorer could not score these pairs; `--judge embedder` ranks by cosine \
             instead and needs no cross-encoder",
        ),
    }
}

pub(super) fn reply(mut stream: std::os::unix::net::UnixStream, resp: &Response) -> Result<()> {
    // A large batch response can be ~1 MB. This is a stalled-reader bound,
    // not an inference bound: the worker is the ONLY embed lane (SPEC §2.1,
    // one serial queue), so a client that requests an embed and never reads
    // its reply pins the whole lane for this long. 30 s was sized as generic
    // headroom and doubled as a self-DoS under exactly that trick. 5 s on a
    // LOCAL unix socket is ~200 KB/s of sustained drain — a healthy client
    // that cannot do that is dead, and a Ctrl-C'd client closes the socket,
    // which errors this write immediately rather than timing out, so the
    // honest exit is not shortened for them. A 1 MB frame measures well
    // under 100 ms over a local socket; 5 s retains a ~50× margin.
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let body = proto::encode_response(resp)?;
    proto::write_frame(&mut stream, body.as_bytes())
}

/// Self-connect to break the listener out of `accept()`.
fn wake(path: &std::path::Path) -> Result<()> {
    let s = std::os::unix::net::UnixStream::connect(path)?;
    // The listener never reads this connection (it only needs it to return from
    // `accept`), so nothing is written.
    s.set_write_timeout(Some(Duration::from_millis(100)))?;
    Ok(())
}

fn short(e: &anyhow::Error) -> String {
    format!("{e:#}")
        .lines()
        .next()
        .unwrap_or_default()
        .to_string()
}

/// Resident set in MiB, from `/proc/self/status` (Linux). `None` where that
/// file does not exist, so callers report "unknown" instead of inventing a
/// number.
pub(super) fn rss_mb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .trim()
                .strip_suffix("kB")
                .unwrap_or(rest.trim())
                .trim()
                .parse()
                .ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::StubEmbedder;
    use std::sync::mpsc::channel;

    fn worker(idle: Duration, sock: std::path::PathBuf) -> Worker {
        worker_with_bound_id(idle, sock, None)
    }

    fn worker_with_bound_id(
        idle: Duration,
        sock: std::path::PathBuf,
        bound_id: Option<(u64, u64)>,
    ) -> Worker {
        Worker {
            residents: crate::daemon::residents::Residents::with_stub_embedder(Box::new(
                StubEmbedder::new(8),
            )),
            idle,
            shutdown: Arc::new(AtomicBool::new(false)),
            served: Arc::new(AtomicU64::new(0)),
            worker_done: Arc::new(AtomicBool::new(false)),
            socket: sock,
            bound_id,
            // Unit harness: return the reason, never exit the test process.
            self_exit: false,
        }
    }

    /// The worker must answer every queued job with one vector per text, and
    /// stop cleanly when the queue closes. This is the scheduling contract in
    /// miniature: no reordering, no batching.
    #[test]
    fn worker_serves_queued_jobs_in_order_and_stops_on_close() {
        // Reads process-global EGR_* knobs through the code under test, so it
        // depends on the env writers: hold the READ lock (src/testlock.rs).
        let _env = crate::testlock::env_shared();
        let dir = std::env::temp_dir().join(format!("egr-test-worker-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("w.sock");
        let listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();

        let (tx, rx) = channel();
        let w = worker(Duration::from_secs(0), sock.clone());
        let served = w.served.clone();
        let handle = std::thread::spawn(move || run(rx, w));

        // Two clients queue up; the worker must serve both.
        let mut streams = Vec::new();
        for text in ["first", "second"] {
            let mut c = std::os::unix::net::UnixStream::connect(&sock).unwrap();
            let (s, _) = listener.accept().unwrap();
            proto::write_frame(
                &mut c,
                proto::encode_request(&proto::Request::Embed {
                    texts: vec![text.to_string()],
                    kind: proto::EmbedKind::Document,
                    model_id: None,
                    runtime: None,
                })
                .as_bytes(),
            )
            .unwrap();
            tx.send(Job {
                stream: s,
                task: Task::Embed {
                    texts: vec![text.to_string()],
                    model_id: Some("stub-8".into()),
                    runtime: None,
                },
            })
            .unwrap();
            streams.push(c);
        }
        drop(tx);
        for (i, mut c) in streams.into_iter().enumerate() {
            let body = proto::read_frame(&mut c).unwrap();
            match proto::decode_response(&body).unwrap() {
                Response::Embed {
                    vectors,
                    dim,
                    truncated,
                } => {
                    assert_eq!(dim, 8);
                    assert_eq!(vectors.len(), 1);
                    assert_eq!(vectors[0].len(), 8, "row {i}");
                    assert_eq!(truncated, 0, "a stub has no token cap to exceed");
                }
                other => panic!("expected vectors, got {other:?}"),
            }
        }
        // Queue closed -> worker exits with the "listener closed" reason.
        assert!(matches!(handle.join().unwrap(), Stop::ChannelClosed));
        assert_eq!(served.load(Ordering::Relaxed), 2);
        drop(listener);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Idle expiry must actually end the worker, and it must not wait a full
    /// idle window when the queue is empty (hence the TICK clamp).
    #[test]
    fn worker_stops_on_idle_deadline() {
        // Reads process-global EGR_* knobs through the code under test, so it
        // depends on the env writers: hold the READ lock (src/testlock.rs).
        let _env = crate::testlock::env_shared();
        let dir = std::env::temp_dir().join(format!("egr-test-idle-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("i.sock");
        let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let (tx, rx) = channel::<Job>();
        let handle = std::thread::spawn(move || run(rx, worker(Duration::from_millis(60), sock)));
        // Hold the sender so the channel is NOT disconnected: the only way out
        // is the idle deadline.
        let stop = handle.join().unwrap();
        assert_eq!(stop, Stop::Idle);
        drop(tx);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A shutdown flag must end the worker once the queue drains (here: it is
    /// already empty). The signal arm is covered by the listener test below,
    /// because the flag is process-global and cannot be scoped to one test
    /// without poisoning every other daemon in the same binary.
    #[test]
    fn worker_honours_shutdown() {
        // Reads process-global EGR_* knobs through the code under test, so it
        // depends on the env writers: hold the READ lock (src/testlock.rs).
        let _env = crate::testlock::env_shared();
        let dir = std::env::temp_dir().join(format!("egr-test-flag-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("f.sock");
        let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let mut w = worker(Duration::from_secs(0), sock);
        w.shutdown = Arc::new(AtomicBool::new(true));
        let (tx, rx) = channel::<Job>();
        let handle = std::thread::spawn(move || run(rx, w));
        // The real listener drops the sender after it sees the flag.
        std::thread::sleep(Duration::from_millis(20));
        drop(tx);
        let stop = handle.join().unwrap();
        assert_eq!(stop, Stop::Requested, "reason: {}", stop.reason());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A queued job must still be answered after a shutdown flag arrives — that
    /// is the difference between draining and aborting.
    #[test]
    fn shutdown_drains_queued_work() {
        // Reads process-global EGR_* knobs through the code under test, so it
        // depends on the env writers: hold the READ lock (src/testlock.rs).
        let _env = crate::testlock::env_shared();
        let dir = std::env::temp_dir().join(format!("egr-test-drain-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("d.sock");
        let listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let mut w = worker(Duration::from_secs(0), sock.clone());
        w.shutdown = Arc::new(AtomicBool::new(true));
        let (tx, rx) = channel::<Job>();
        let handle = std::thread::spawn(move || run(rx, w));

        let mut c = std::os::unix::net::UnixStream::connect(&sock).unwrap();
        let (s, _) = listener.accept().unwrap();
        tx.send(Job {
            stream: s,
            task: Task::Embed {
                texts: vec!["queued".into()],
                model_id: None,
                runtime: None,
            },
        })
        .unwrap();
        drop(tx);

        let body = proto::read_frame(&mut c).unwrap();
        match proto::decode_response(&body).unwrap() {
            Response::Embed { vectors, .. } => assert_eq!(vectors.len(), 1),
            other => panic!("drain must answer, got {other:?}"),
        }
        assert_eq!(handle.join().unwrap(), Stop::Requested);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `Score` reply must carry what THIS request lost, not the resident
    /// scorer's lifetime total.
    ///
    /// The scorer lives as long as the residency does, so a lifetime counter
    /// makes one oversized query poison every later caller: the client compares
    /// the reply against the mark it took before its call, sees a nonzero
    /// count, and refuses a perfectly good query. Measured on the real binary
    /// before the delta was added: an oversized query refused, and the next
    /// ordinary `quick` was refused too ("the daemon reported 120 texts cut").
    #[test]
    fn a_score_reply_reports_only_its_own_cuts() {
        struct CutScorer {
            cut: u64,
            /// Cuts this scorer will add on its NEXT `score` call.
            cut_now: u64,
        }
        impl crate::judge::Scorer for CutScorer {
            fn name(&self) -> &str {
                "cut-scorer"
            }
            fn source(&self) -> &'static str {
                "rerank"
            }
            fn score(&mut self, pairs: &[crate::judge::Pair<'_>]) -> anyhow::Result<Vec<f32>> {
                // The cut happens DURING the call, which is the only way the
                // delta can be nonzero: `since` is taken before it.
                self.cut += self.cut_now;
                Ok(vec![0.0; pairs.len()])
            }
            fn truncated(&self) -> crate::limits::Truncated {
                crate::limits::Truncated {
                    count: self.cut,
                    limit: 2048,
                    ..crate::limits::Truncated::default()
                }
            }
        }

        fn count(s: &CutScorer) -> u64 {
            crate::judge::Scorer::truncated(s).count
        }

        // A caller arrives after an earlier request already cut 40 texts. The
        // resident's lifetime counter is 40 and this request cuts none.
        let mut s = CutScorer {
            cut: 40,
            cut_now: 0,
        };
        match score_response(&mut s, "q", &["a".to_string()]) {
            Response::Score { truncated, .. } => assert_eq!(
                truncated, 0,
                "a clean request must not inherit the previous caller's cuts"
            ),
            other => panic!("expected a score reply, got {other:?}"),
        }

        // This request cuts 2 of its own; the reply must say 2, not 42.
        s.cut_now = 2;
        match score_response(&mut s, "q", &["a".to_string()]) {
            Response::Score { truncated, .. } => assert_eq!(
                truncated, 2,
                "the reply must be the delta, not the resident's lifetime total"
            ),
            other => panic!("expected a score reply, got {other:?}"),
        }
        assert_eq!(count(&s), 42, "the scorer keeps the lifetime count");
    }

    #[test]
    fn rss_is_reported_or_honestly_unknown() {
        match rss_mb() {
            Some(mb) => assert!(mb > 0, "a live process has resident memory"),
            None => assert!(!cfg!(target_os = "linux")),
        }
    }

    /// The orphan verdict, on the three filesystem states that matter:
    /// same inode = ours; different inode = someone else's node; missing node
    /// = not a verdict (the daemon's own shutdown unlinks it too).
    #[test]
    fn orphan_check_compares_the_bound_inode_not_existence() {
        let dir = std::env::temp_dir().join(format!("egr-test-orphan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("o.sock");
        let l = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let ours = inode_of(&std::fs::metadata(&sock).unwrap());

        assert!(
            !is_orphaned(&sock, None),
            "no bound id captured: not a verdict"
        );
        assert!(
            !is_orphaned(&sock, Some(ours)),
            "our own inode is not orphaning"
        );

        // Rename our node out of the way, bind a dummy node at the same path:
        // a different (dev, ino) that answers to the same name.
        std::fs::rename(&sock, dir.join("ours.sock")).unwrap();
        let _dummy = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        assert!(
            is_orphaned(&sock, Some(ours)),
            "a replaced inode at the path IS orphaning"
        );

        // Node gone entirely (shutdown unlinks it): not a verdict either way.
        std::fs::remove_file(&sock).unwrap();
        assert!(!is_orphaned(&sock, Some(ours)));
        drop(_dummy);
        drop(l);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A live worker must actually stop with the loud reason after its node is
    /// replaced — the countdown version of the 12:20 observation, asserted
    /// fast via `EGR_TEST_ORPHAN_CHECK_MS`.
    #[test]
    fn a_worker_whose_node_is_replaced_stops_as_orphaned() {
        let _env = crate::testlock::env();
        unsafe { std::env::set_var("EGR_TEST_ORPHAN_CHECK_MS", "50") };
        let dir = std::env::temp_dir().join(format!("egr-test-orphaned-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("o.sock");
        let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let bound = inode_of(&std::fs::metadata(&sock).unwrap());

        let runner = std::thread::spawn({
            let sock = sock.clone();
            move || {
                run(
                    std::sync::mpsc::channel::<Job>().1,
                    worker_with_bound_id(Duration::from_secs(0), sock, Some(bound)),
                )
            }
        });
        // Replace the node out from under the running worker.
        std::thread::sleep(Duration::from_millis(120));
        std::fs::remove_file(&sock).unwrap();
        let _dummy = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        let stop = runner.join().unwrap();
        assert_eq!(stop, Stop::Orphaned, "reason: {}", stop.reason());
        unsafe { std::env::remove_var("EGR_TEST_ORPHAN_CHECK_MS") };
        drop(_dummy);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
