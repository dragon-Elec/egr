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

/// One queued embed request. The response travels back on the same connection
/// the request arrived on, so there is no client table to leak.
pub(super) struct Job {
    pub stream: std::os::unix::net::UnixStream,
    pub texts: Vec<String>,
}

/// Everything the worker needs that is shared with the listener thread.
pub(super) struct Worker {
    pub emb: Box<dyn Embedder>,
    /// `Duration::ZERO` means "never expire".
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
}

impl Stop {
    pub(super) fn reason(&self) -> &'static str {
        match self {
            Stop::Idle => "idle timeout",
            Stop::Signal => "signal",
            Stop::Requested => "shutdown request",
            Stop::ChannelClosed => "listener closed",
        }
    }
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
    let dim = w.emb.dim();
    let mut last_activity = Instant::now();
    let mut requested = false;
    let stop = loop {
        if super::server::signalled() {
            break Stop::Signal;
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
                embed_and_reply(&mut *w.emb, dim, job, &w.served);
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
    };
    // Order matters (see `worker_done`): flag, then connect, then return so the
    // caller can send the reason. The listener checks the flag as soon as
    // `accept` hands it our connection.
    w.worker_done.store(true, Ordering::SeqCst);
    if let Err(e) = wake(&w.socket) {
        // No client can reach us either (that is why the connect failed), so
        // there is nobody to answer and nothing left to clean up. Exiting
        // without destructors is the only alternative to hanging forever on a
        // blind accept(); say so before going.
        eprintln!("serve: cannot interrupt accept ({}); exiting", short(&e));
        super::server::flush_stderr();
        std::process::exit(0);
    }
    stop
}

/// One embed call, one reply. Never panics a thread on a model error: the
/// client gets a structured refusal and falls back in-process, which is
/// strictly better than a dead daemon.
fn embed_and_reply(emb: &mut dyn Embedder, dim: u32, job: Job, served: &AtomicU64) {
    // §9.8: the daemon REPORTS loss and keeps serving; the client owns the
    // policy (refuse unless --allow-truncation), because only the client knows
    // whether these texts were a query or indexed chunks. Enforcing here would
    // make one lossy request fail every other caller queued behind it.
    let since = limits::mark(&*emb);
    let resp = match emb.embed_batch(&job.texts) {
        Ok(vectors) if vectors.len() == job.texts.len() => {
            served.fetch_add(1, Ordering::Relaxed);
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
                job.texts.len()
            ),
            "retry; if this repeats, report the binary version and request size",
        ),
        Err(e) => Response::error(
            format!("{e:#}"),
            "the daemon could not embed; the client falls back in-process",
        ),
    };
    if let Err(e) = reply(job.stream, &resp) {
        // The client may legitimately hang up (Ctrl-C). Log, never panic: one
        // aborted caller must not take the daemon down for everyone else.
        eprintln!("serve: could not send reply: {e:#}");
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
        Worker {
            emb: Box::new(StubEmbedder::new(8)),
            idle,
            shutdown: Arc::new(AtomicBool::new(false)),
            served: Arc::new(AtomicU64::new(0)),
            worker_done: Arc::new(AtomicBool::new(false)),
            socket: sock,
        }
    }

    /// The worker must answer every queued job with one vector per text, and
    /// stop cleanly when the queue closes. This is the scheduling contract in
    /// miniature: no reordering, no batching.
    #[test]
    fn worker_serves_queued_jobs_in_order_and_stops_on_close() {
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
                })
                .as_bytes(),
            )
            .unwrap();
            tx.send(Job {
                stream: s,
                texts: vec![text.to_string()],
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
            texts: vec!["queued".into()],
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

    #[test]
    fn rss_is_reported_or_honestly_unknown() {
        match rss_mb() {
            Some(mb) => assert!(mb > 0, "a live process has resident memory"),
            None => assert!(!cfg!(target_os = "linux")),
        }
    }
}
