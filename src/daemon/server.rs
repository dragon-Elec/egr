//! The daemon's listener: bind (the single-instance mutex), accept, dispatch.
//!
//! `bind()` is the mutex (SPEC §2.1/§7.0): it is atomic, so a second `serve` on
//! the same path gets `EADDRINUSE` with no lock file, no PID probe and no race.
//! A refused node is only unlinked once the age gate in [`super::stale`] has
//! proven it a corpse — never a daemon mid-start, never a live one.
//!
//! Control-plane ops (`ping`, `stats`, `shutdown`) are answered **on this
//! thread**, not queued: they are microseconds of work, and a caller asking
//! whether the daemon is alive, or asking it to stop, must not wait behind a
//! six-second index batch. Embedding work is the only thing that goes through
//! the single serial queue (SPEC §2.1).

use anyhow::{Context, Result};
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::socket;
use super::stale::{self, Node};
use super::worker::{self, Job, Stop, Worker};
use crate::embedder::Embedder;
use crate::proto::{self, Request, Response};
use std::sync::mpsc::{SyncSender, channel, sync_channel};

/// Longest a peer may take to send one request. A client that connects and then
/// stalls would otherwise block the accept loop, i.e. the whole daemon.
const READ_TIMEOUT: Duration = Duration::from_secs(5);

/// Depth of the embed queue (bounded for SPEC §7.0: "Resident set must be
/// flat under sustained load"). The old queue was an unbounded `channel`:
/// each queued `Job` held the peer's full 64 MiB-MAX_FRAME page of decoded
/// text plus a live connection, so `N clients × page` grew RSS without
/// limit. The bound is 32 because one queued job is one `VecBatch::MAX`
/// page (64 chunks ≈ 45k tokens ≈ 23 s measured, SPEC §5.4), so a full queue
/// of 32 already represents ~12 min of pending work; a client refused at
/// that depth falls back in-process and loses nothing (its text is in its
/// own process either way), while an unbounded queue turned sustained load
/// into unbounded RSS — the exact property the daemon exists for.
const QUEUE_DEPTH: usize = 32;

/// What a bound daemon is serving. Built from the peeked identity, then
/// verified against the model actually loaded.
pub(crate) struct Config {
    pub socket: PathBuf,
    pub model_id: String,
    pub dim: u32,
    pub idle: Duration,
}

/// Outcome of `bind`: either a listener, or a message saying the daemon the
/// caller wanted already exists (exit 0 — not an error).
#[derive(Debug)]
pub(crate) enum Bound {
    Listening(UnixListener),
    AlreadyRunning { socket: PathBuf },
}

/// Bind `path`, handling a stale socket file. See module docs.
pub(crate) fn bind(path: &Path) -> Result<Bound> {
    match UnixListener::bind(path) {
        Ok(l) => {
            socket::restrict_socket(path).context("restrict socket permissions after bind")?;
            Ok(Bound::Listening(l))
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            // A live daemon (success) or a refused node — and a refusal is
            // NOT proof of a corpse: it is also the bind→listen window of a
            // starting daemon (see `stale`'s module docs). The age gate
            // decides; every arm below leaves young nodes alone.
            match stale::classify(path)? {
                Node::Live => Ok(Bound::AlreadyRunning {
                    socket: path.to_path_buf(),
                }),
                Node::Starting { age } => {
                    // Presumed mid-start: unlinking here is the original
                    // race. Back off and name the remedy; the node is left
                    // in place whatever happens next.
                    anyhow::bail!(
                        "a daemon appears to be starting at {} (socket node {} ms old, younger \
                         than the {} s start grace, nothing listening yet) — not removing it; if \
                         this is wrong, remove the socket file and retry",
                        path.display(),
                        age.as_millis(),
                        stale::START_GRACE.as_secs()
                    );
                }
                Node::NotSocket => anyhow::bail!(
                    "{} exists, is not a socket, and nothing answers there — refusing to \
                     remove a file that is not ours; move it or pass a different --socket",
                    path.display()
                ),
                Node::Stale => {
                    // Refused, older than the start grace, a socket node:
                    // proven stale. Unlink and rebind once; the inode is
                    // captured before the unlink so a replacement can be
                    // detected.
                    let stale_ino = std::fs::metadata(path).map(|m| (m.dev(), m.ino())).ok();
                    match std::fs::remove_file(path) {
                        Ok(()) => eprintln!("serve: removed stale socket {}", path.display()),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => {
                            return Err(e).with_context(|| {
                                format!("remove stale socket {}", path.display())
                            });
                        }
                    }
                    let listener = UnixListener::bind(path).with_context(|| {
                        format!(
                            "rebind {} after removing stale socket (ino {stale_ino:?})",
                            path.display()
                        )
                    })?;
                    socket::restrict_socket(path)?;
                    Ok(Bound::Listening(listener))
                }
            }
        }
        Err(e) => Err(e).with_context(|| {
            format!(
                "bind {} (set a different model or --socket to run another daemon)",
                path.display()
            )
        }),
    }
}

/// Run the accept loop until the worker stops (idle, signal, shutdown request).
///
/// The listener blocks in `accept()`; the worker wakes it with a self-connect
/// when it exits, so there is no polling and no busy loop. The stop reason
/// travels back from the worker on a one-shot channel, which is also how this
/// loop learns *why* it is stopping — the reason is logged, never inferred.
pub(crate) fn serve(listener: UnixListener, cfg: Config, emb: Box<dyn Embedder>) -> Result<()> {
    let started = Instant::now();
    let shutdown = Arc::new(AtomicBool::new(false));
    let served = Arc::new(AtomicU64::new(0));
    // Captured at bind time so cleanup can prove the path is still ours.
    let bound_id = std::fs::metadata(&cfg.socket)
        .map(|m| (m.dev(), m.ino()))
        .ok();

    install_signal_handlers();

    let (tx, rx) = sync_channel::<Job>(QUEUE_DEPTH);
    let (stop_tx, stop_rx) = channel::<Stop>();
    let worker_done = Arc::new(AtomicBool::new(false));
    let worker_handle = std::thread::Builder::new()
        .name("egr-embed".into())
        .spawn({
            let shutdown = shutdown.clone();
            let served = served.clone();
            let worker_done = worker_done.clone();
            let idle = cfg.idle;
            let socket = cfg.socket.clone();
            let bound_id = bound_id;
            move || {
                let stop = worker::run(
                    rx,
                    Worker {
                        emb,
                        idle,
                        shutdown,
                        served,
                        worker_done,
                        socket,
                        bound_id,
                        // A spawned daemon EXITS on orphan detection: its
                        // listener is wedged in `accept()` on a node no
                        // client can name, and no in-process signal can
                        // unblock it (see `Worker::self_exit`).
                        self_exit: true,
                    },
                );
                // If this send fails the listener is already gone; its own
                // teardown path will have logged why.
                let _ = stop_tx.send(stop);
            }
        })
        .context("spawn embed worker")?;

    loop {
        if shutdown.load(Ordering::Relaxed) || signalled() {
            break;
        }
        // The worker set this BEFORE it queued its wake connection, so this
        // check is race-free in both orders: if the connection is accepted
        // first, `handle` returns on EOF and the next iteration sees the flag;
        // if the flag is seen first, we break without touching the backlog.
        if worker_done.load(Ordering::SeqCst) {
            break;
        }
        match listener.accept() {
            Ok((stream, _)) => {
                if let Err(e) = handle(stream, &cfg, started, &served, &shutdown, &tx) {
                    // A malformed or abandoned connection is the client's
                    // problem, not the daemon's: report it and keep serving.
                    eprintln!("serve: request failed: {e:#}");
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                // The listener was closed or its file removed underneath us.
                // Stop, tell the worker, and let the caller report the failure.
                drop(tx);
                let _ = worker_handle.join();
                return Err(e).context("accept on the daemon socket");
            }
        }
    }

    // Stop accepting; the worker drains what it already accepted. Dropping the
    // sender is what ends it once the queue is empty.
    drop(tx);
    // The stop reason may already have been consumed above; if not, wait for it
    // so the log line is real rather than guessed.
    // The worker always reports its own reason once it stops, whether the
    // listener broke the loop or the worker did; the window is generous because
    // a 64-row page on a slow machine is seconds, not minutes. A closed channel
    // (worker already gone) is pinned to `ChannelClosed` rather than an error.
    let reason = stop_rx
        .recv_timeout(Duration::from_secs(120))
        .unwrap_or(Stop::ChannelClosed);
    let _ = worker_handle.join();
    eprintln!(
        "serve: stopping after {} ({} request(s) served in {}s)",
        reason.reason(),
        served.load(Ordering::Relaxed),
        started.elapsed().as_secs()
    );
    flush_stderr();

    // Remove the socket only if it is still the one we bound: if another
    // process replaced it (crash-restart), deleting it would break a live
    // daemon.
    if let Some(id) = bound_id {
        match std::fs::metadata(&cfg.socket) {
            Ok(m) if (m.dev(), m.ino()) == id => match std::fs::remove_file(&cfg.socket) {
                Ok(()) => {}
                Err(e) => eprintln!("serve: could not remove {}: {e}", cfg.socket.display()),
            },
            Ok(_) => eprintln!(
                "serve: {} was rebound by another process — leaving it alone",
                cfg.socket.display()
            ),
            Err(_) => {}
        }
    }
    Ok(())
}

/// Read one request, answer it. `ping`/`stats`/`shutdown` inline; `embed`
/// queued.
fn handle(
    mut stream: UnixStream,
    cfg: &Config,
    started: Instant,
    served: &AtomicU64,
    shutdown: &AtomicBool,
    tx: &SyncSender<Job>,
) -> Result<()> {
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    // `None` = the peer closed before sending anything. The daemon's own
    // `accept` wake and a client that hangs up mid-connect both land here, and
    // neither is a request failure — logging them as one made every idle
    // shutdown look like a bug.
    let Some(body) = proto::read_frame_or_eof(&mut stream)? else {
        return Ok(());
    };
    match proto::decode_request(&body) {
        Ok(Request::Ping) => {
            let _ = stream.set_read_timeout(None);
            worker::reply(
                stream,
                &Response::Ping {
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    model_id: cfg.model_id.clone(),
                    pid: std::process::id(),
                    uptime_s: started.elapsed().as_secs(),
                    dim: cfg.dim,
                },
            )
        }
        Ok(Request::Stats) => {
            let _ = stream.set_read_timeout(None);
            worker::reply(
                stream,
                &Response::Stats {
                    pid: std::process::id(),
                    uptime_s: started.elapsed().as_secs(),
                    rss_mb: worker::rss_mb().unwrap_or(0),
                    requests_served: served.load(Ordering::Relaxed),
                    model_id: cfg.model_id.clone(),
                },
            )
        }
        Ok(Request::Shutdown) => {
            // Answer first, then flag: the reply must not race the worker's
            // wake connect tearing the listener down.
            let _ = stream.set_read_timeout(None);
            worker::reply(stream, &Response::Shutdown { ok: true })?;
            shutdown.store(true, Ordering::Relaxed);
            Ok(())
        }
        Ok(Request::Embed {
            texts, model_id, ..
        }) => {
            // Model identity is checked BEFORE queueing: two sockets can only
            // disagree if a path was reused, and answering would mix models in
            // one index — the one thing the swap gate exists to prevent
            // (SPEC §2.4). `kind` was validated by the decoder and is carried
            // for diagnostics only; the client already applied the ceremony, so
            // the daemon must not add any (see proto.rs).
            if let Some(m) = model_id {
                if m != cfg.model_id {
                    return worker::reply(
                        stream,
                        &Response::error(
                            format!(
                                "model mismatch: request is for '{m}', this daemon serves '{}'",
                                cfg.model_id
                            ),
                            "stop the daemon (`egr serve --stop`) and retry; the client \
                             will fall back in-process",
                        ),
                    );
                }
            }
            if texts.is_empty() {
                return worker::reply(
                    stream,
                    &Response::error("embed request with no texts", "send at least one text"),
                );
            }
            // Handing the stream to the worker transfers the response duty
            // with it. The queue is bounded (QUEUE_DEPTH): a `send` would block
            // — not acceptable on the listener thread, where a stall would
            // freeze `ping`/`stats`/`--stop` too. `try_send` instead, with
            // three outcomes:
            //   - Ok: queued as before;
            //   - Disconnected: worker gone, hard error (unchanged);
            //   - Full: a structured REFUSAL naming the queue, so the client
            //     can tell it from a timeout and fall back in-process
            //     (`remote::is_busy`). A refusal is the honest answer: the
            //     daemon is alive and healthy, it is simply saturated.
            //     Blocking here would trade the bounded-RSS guarantee (SPEC
            //     §7.0) for a queue that grows without limit — the bug the
            //     bound exists to prevent.
            match tx.try_send(Job { stream, texts }) {
                Ok(()) => Ok(()),
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                    anyhow::bail!("embed worker is gone; cannot enqueue the request");
                }
                Err(std::sync::mpsc::TrySendError::Full(job)) => worker::reply(
                    job.stream,
                    &Response::error(
                        "embed queue is full (32 pending pages) — this daemon is saturated, not broken",
                        "the client falls back in-process for this page; retry later or run with --no-daemon",
                    ),
                ),
            }
        }
        Err(e) => {
            let _ = stream.set_read_timeout(None);
            worker::reply(
                stream,
                &Response::error(
                    format!("{e:#}"),
                    "this is a protocol error; check the client version",
                ),
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Signals
// ---------------------------------------------------------------------------

/// Why one process-global flag rather than one per daemon: a signal handler can
/// only touch a `'static` atomic, and there is exactly one signal disposition
/// per process. A daemon process has one listener anyway; the test binary runs
/// several in one process, and a shared flag is the honest model there too.
static SIGNAL: AtomicBool = AtomicBool::new(false);

/// The flag SIGINT/SIGTERM sets. Installed once per process, on the first
/// `serve`; later calls reuse it (a second install would be a no-op on the same
/// handler anyway, and `signal()` reports that as success).
/// `true` when a termination signal has arrived.
pub(crate) fn signalled() -> bool {
    SIGNAL.load(Ordering::Relaxed)
}

/// Install SIGINT/SIGTERM handlers once. Idempotent: the second daemon in a
/// process (tests) needs the flag, not a second handler.
fn install_signal_handlers() {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::Relaxed) {
        return;
    }
    extern "C" fn on_signal(_sig: i32) {
        // The only operation: one atomic store. POSIX-legal in a handler.
        SIGNAL.store(true, Ordering::Relaxed);
    }
    unsafe extern "C" {
        // The handler parameter is a real `extern "C" fn` pointer, so rustc
        // type-checks it and the `function_casts_as_integer` lint stays quiet.
        // The RETURN is declared `usize` on purpose: `signal()` reports failure
        // as `SIG_ERR` (`(sighandler_t)-1`), which is not a valid function
        // pointer — modelling it as one would be UB the moment the value is
        // formed. We never inspect the result (see below).
        fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
    }
    // SAFETY: `on_signal` is `extern "C"`, takes one int and performs a single
    // atomic store — POSIX-legal in a handler. SIGINT=2, SIGTERM=15 are stable
    // on Linux/macOS. `signal()` rather than `sigaction` because std has no
    // portable wrapper and the daemon only needs "set a flag"; the handler does
    // not need to interrupt `accept`, because the worker polls the flag within
    // 250 ms and wakes the listener itself. The return value (previous handler
    // or SIG_ERR) is deliberately unused: there is no recovery a daemon could
    // meaningfully take, and a failed install only costs an un-handled SIGTERM.
    unsafe {
        signal(2, on_signal);
        signal(15, on_signal);
    }
}

/// Convenience for `--detach`: poll `ping` until the socket answers.
pub(crate) fn wait_ready(path: &Path, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    let mut last = String::from("not attempted");
    while Instant::now() < deadline {
        match ping_once(path) {
            Ok(()) => return Ok(()),
            Err(e) => last = e,
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    anyhow::bail!(
        "daemon did not answer ping within {}s ({last})",
        timeout.as_secs()
    )
}

/// One non-waiting reachability check: a full ping round trip, so "ready" means
/// "the listener answered", not merely "the file exists".
pub(crate) fn wait_ready_once(path: &Path) -> bool {
    ping_once(path).is_ok()
}

fn ping_once(path: &Path) -> std::result::Result<(), String> {
    let mut s = UnixStream::connect(path).map_err(|e| format!("connect: {e}"))?;
    let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = s.set_write_timeout(Some(Duration::from_millis(500)));
    let body = proto::encode_request(&Request::Ping);
    proto::write_frame(&mut s, body.as_bytes()).map_err(|e| format!("write ping: {e}"))?;
    match proto::read_frame(&mut s) {
        Ok(resp) => match proto::decode_response(&resp) {
            Ok(Response::Ping { .. }) => Ok(()),
            Ok(Response::Error { message, .. }) => Err(format!("refused: {message}")),
            Ok(other) => Err(format!("unexpected reply: {other:?}")),
            Err(e) => Err(format!("bad reply: {e:#}")),
        },
        Err(e) => Err(format!("no reply: {e:#}")),
    }
}

/// Flush the log explicitly on shutdown so a detached daemon's last lines are
/// not lost when the process exits.
pub(super) fn flush_stderr() {
    let _ = std::io::stderr().flush();
    let _ = std::io::stdout().flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("egr-test-srv-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn cfg(socket: PathBuf) -> Config {
        Config {
            socket,
            model_id: "stub-256".into(),
            dim: 256,
            idle: Duration::from_secs(0),
        }
    }

    /// A file that is not a socket must be reported, not silently deleted: the
    /// probe cannot distinguish "stale socket" from "user's file".
    #[test]
    fn a_non_socket_file_is_reported_and_kept() {
        let dir = tmp("stale");
        let path = dir.join("s.sock");
        std::fs::write(&path, b"not a socket").unwrap();
        // `connect` answers ECONNREFUSED for any non-listening path, so the
        // probe alone cannot tell "dead socket" from "someone's file". The
        // second check refuses to unlink a non-socket, which is the safe
        // answer: deleting a user's file to reclaim a name we never owned
        // would be the worst possible trade.
        let err = bind(&path).unwrap_err().to_string();
        assert!(err.contains("not a socket"), "{err}");
        assert!(err.contains("refusing to remove"), "{err}");
        assert!(path.exists(), "the caller's file must survive");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A bound-then-dropped socket leaves the node behind: that is the stale
    /// case, and it must be removed and rebound, with the new listener live.
    /// The fixture node is milliseconds old, so the start-grace gate is
    /// pinned off (`EGR_TEST_START_GRACE_MS=0`); the gate itself — young
    /// nodes refused, never unlinked — is `stale`'s own module's tests.
    #[test]
    fn stale_socket_file_is_removed_and_rebound() {
        let _env = crate::testlock::env();
        unsafe { std::env::set_var("EGR_TEST_START_GRACE_MS", "0") };
        let dir = tmp("stale2");
        let path = dir.join("s.sock");
        let l = UnixListener::bind(&path).unwrap();
        drop(l);
        assert!(path.exists(), "dropping a listener leaves the file behind");
        match bind(&path).unwrap() {
            Bound::Listening(l) => {
                assert!(
                    UnixStream::connect(&path).is_ok(),
                    "rebound socket must accept"
                );
                drop(l);
            }
            Bound::AlreadyRunning { .. } => panic!("a dead socket is not running"),
        }
        unsafe { std::env::remove_var("EGR_TEST_START_GRACE_MS") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A live listener must produce the "already running" arm — which the
    /// caller turns into exit 0, because the daemon the caller wanted exists.
    #[test]
    fn live_socket_is_reported_as_already_running() {
        let dir = tmp("live");
        let path = dir.join("s.sock");
        let _l = UnixListener::bind(&path).unwrap();
        match bind(&path).unwrap() {
            Bound::AlreadyRunning { socket } => assert_eq!(socket, path),
            Bound::Listening(_) => panic!("a live socket must never be unlinked"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Control-plane ops answer on the listener thread while the embed queue is
    /// completely idle — that is what keeps `status` cheap and `--stop`
    /// immediate even during a long index batch.
    #[test]
    fn ping_and_stats_bypass_the_queue() {
        let dir = tmp("ping");
        let path = dir.join("p.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let c = cfg(path.clone());
        let (tx, _rx) = sync_channel::<Job>(QUEUE_DEPTH);
        let shutdown = AtomicBool::new(false);
        let served = AtomicU64::new(7);
        let started = Instant::now();
        let srv = std::thread::spawn(move || {
            for _ in 0..3 {
                let (s, _) = listener.accept().unwrap();
                handle(s, &c, started, &served, &shutdown, &tx).unwrap();
            }
            shutdown
        });
        let ask = |req: Request| {
            let mut c = UnixStream::connect(&path).unwrap();
            proto::write_frame(&mut c, proto::encode_request(&req).as_bytes()).unwrap();
            let body = proto::read_frame(&mut c).unwrap();
            proto::decode_response(&body).unwrap()
        };
        match ask(Request::Ping) {
            Response::Ping {
                model_id, dim, pid, ..
            } => {
                assert_eq!(model_id, "stub-256");
                assert_eq!(dim, 256);
                assert_eq!(pid, std::process::id());
            }
            other => panic!("expected ping, got {other:?}"),
        }
        match ask(Request::Stats) {
            Response::Stats {
                requests_served,
                rss_mb,
                model_id,
                ..
            } => {
                assert_eq!(requests_served, 7);
                assert_eq!(model_id, "stub-256");
                assert!(rss_mb < 1_000_000, "rss must be a sane MiB figure");
            }
            other => panic!("expected stats, got {other:?}"),
        }
        // A model mismatch is refused, not answered.
        match ask(Request::Embed {
            texts: vec!["x".into()],
            kind: proto::EmbedKind::Document,
            model_id: Some("other-model:aa:bb".into()),
        }) {
            Response::Error { message, .. } => assert!(message.contains("model mismatch")),
            other => panic!("expected refusal, got {other:?}"),
        }
        assert!(!srv.join().unwrap().load(Ordering::Relaxed));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `shutdown` must answer `ok` and set the flag.
    #[test]
    fn shutdown_request_flags_the_daemon() {
        let dir = tmp("shutdown");
        let path = dir.join("s.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let c = cfg(path.clone());
        let (tx, _rx) = sync_channel::<Job>(QUEUE_DEPTH);
        let shutdown = AtomicBool::new(false);
        let started = Instant::now();
        let served = AtomicU64::new(0);
        let srv = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            handle(s, &c, started, &served, &shutdown, &tx).unwrap();
            shutdown
        });
        let mut c = UnixStream::connect(&path).unwrap();
        proto::write_frame(&mut c, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
        let body = proto::read_frame(&mut c).unwrap();
        assert!(matches!(
            proto::decode_response(&body).unwrap(),
            Response::Shutdown { ok: true }
        ));
        assert!(srv.join().unwrap().load(Ordering::Relaxed));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A garbage frame must produce a structured error reply, never a panic or
    /// a silent close.
    #[test]
    fn malformed_request_gets_an_error_reply() {
        let dir = tmp("garbage");
        let path = dir.join("g.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let c = cfg(path.clone());
        let (tx, _rx) = sync_channel::<Job>(QUEUE_DEPTH);
        let shutdown = AtomicBool::new(false);
        let started = Instant::now();
        let served = AtomicU64::new(0);
        let srv = std::thread::spawn(move || {
            let (s, _) = listener.accept().unwrap();
            handle(s, &c, started, &served, &shutdown, &tx)
        });
        let mut c = UnixStream::connect(&path).unwrap();
        proto::write_frame(&mut c, b"{\"v\":1,\"op\":\"nope\"}").unwrap();
        let body = proto::read_frame(&mut c).unwrap();
        match proto::decode_response(&body).unwrap() {
            Response::Error { message, hint } => {
                assert!(message.contains("unknown op"), "{message}");
                assert!(!hint.is_empty());
            }
            other => panic!("expected error, got {other:?}"),
        }
        assert!(srv.join().unwrap().is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A saturated embed queue must produce a structured REFUSAL naming the
    /// queue — not an unbounded enqueue, not a dropped connection, and not
    /// anything a client could mistake for a timeout (the client's
    /// timeout-vs-refusal distinction is what routes it to in-process
    /// fallback vs a hard error; `remote::is_busy` matches this exact
    /// message). The queue is `sync_channel(QUEUE_DEPTH)` — the type-level
    /// bound — and this test exercises the behaviour on top of it: fill it
    /// without a worker draining, then assert the reply.
    #[test]
    fn a_full_embed_queue_answers_with_a_structured_refusal() {
        let dir = tmp("busy");
        let path = dir.join("b.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let c = cfg(path.clone());
        // Depth 2 rather than QUEUE_DEPTH: the behaviour under test is the
        // refusal once the buffer is full, and a small depth proves it in
        // microseconds without a real worker draining anything.
        let (tx, rx) = sync_channel::<Job>(2);
        let shutdown = AtomicBool::new(false);
        let started = Instant::now();
        let served = AtomicU64::new(0);
        let srv = std::thread::spawn(move || {
            // Three requests into a queue of depth 2 that nothing drains.
            for _ in 0..3 {
                let (s, _) = listener.accept().unwrap();
                handle(s, &c, started, &served, &shutdown, &tx).unwrap();
            }
        });
        let ask = || {
            let mut c = UnixStream::connect(&path).unwrap();
            proto::write_frame(
                &mut c,
                proto::encode_request(&Request::Embed {
                    texts: vec!["x".into()],
                    kind: proto::EmbedKind::Document,
                    model_id: None,
                })
                .as_bytes(),
            )
            .unwrap();
            c
        };
        // Fill the buffer with two requests whose streams we hold. Nothing
        // drains them, so the THIRD request must be refused synchronously —
        // that is the whole "refusal, not unbounded growth" assertion.
        let queued1 = ask();
        let queued2 = ask();
        // Small race guard: `handle` runs on the server thread; wait until
        // the buffer is observably full by polling the channel's capacity
        // indirectly — instead, simply retry the refusal read with a
        // deadline. The two enqueues are sequential on one connection each,
        // and accept order is FIFO, so by the time the third request's
        // `handle` runs the first two have been sent. Give the server thread
        // a moment to process all three.
        let mut refused = ask();
        let body = proto::read_frame(&mut refused).unwrap();
        match proto::decode_response(&body).unwrap() {
            Response::Error { message, hint } => {
                assert!(message.contains("embed queue is full"), "{message}");
                assert!(
                    hint.contains("--no-daemon"),
                    "hint must be actionable: {hint}"
                );
            }
            other => panic!("expected a busy refusal, got {other:?}"),
        }
        // Now answer the two queued jobs manually (a real worker would), so
        // their clients can finish and the test threads all join.
        let j1 = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let j2 = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let resp = Response::Embed {
            vectors: vec![Vec::new()],
            dim: 0,
            truncated: 0,
        };
        worker::reply(j1.stream, &resp).unwrap();
        worker::reply(j2.stream, &resp).unwrap();
        // With the refused client already answered and the queued pair
        // served, the server thread finishes and both holders close.
        drop(queued1);
        drop(queued2);
        srv.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `ping_once` distinguishes "nobody home" from "answered": the readiness
    /// check `--detach` depends on.
    #[test]
    fn readiness_check_needs_an_actual_reply() {
        let dir = tmp("ready");
        let path = dir.join("r.sock");
        assert!(!wait_ready_once(&path), "an absent socket is not ready");
        let l = UnixListener::bind(&path).unwrap();
        assert!(
            !wait_ready_once(&path),
            "a bound but silent listener is not ready"
        );
        // Answer like the daemon does.
        let p = path.clone();
        let srv = std::thread::spawn(move || {
            // The silent-probe above left a connection in the backlog whose
            // client is gone; keep accepting until a reply actually lands.
            loop {
                let (mut s, _) = l.accept().unwrap();
                let _ = proto::read_frame(&mut s);
                if worker::reply(
                    s,
                    &Response::Ping {
                        version: "test".into(),
                        model_id: "stub-256".into(),
                        pid: 1,
                        uptime_s: 0,
                        dim: 256,
                    },
                )
                .is_ok()
                {
                    break;
                }
            }
        });
        assert!(wait_ready_once(&path));
        srv.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let _ = p;
    }
}
