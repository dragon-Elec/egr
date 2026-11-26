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
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::socket;
use super::stale::{self, Node};
use super::worker::{self, Job, Stop, Task, Worker};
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
pub(crate) fn serve(
    listener: UnixListener,
    cfg: Config,
    residents: super::residents::Residents,
) -> Result<()> {
    let started = Instant::now();
    let shutdown = Arc::new(AtomicBool::new(false));
    let served = Arc::new(AtomicU64::new(0));
    // What this daemon can serve, computed ONCE: `servable_models` hashes the
    // weight blobs to derive `model_id`, and doing that per `ping` would put a
    // ~80 MB blake3 read in front of every `status`, `stop` and client attach.
    // The artifact set cannot change under a running daemon (a model added on
    // disk needs a restart to be picked up, exactly like every other identity
    // decision here), so one scan at startup is the whole truth.
    let servable = Arc::new(super::residents::servable_models());
    // Captured at bind time so cleanup can prove the path is still ours.
    let bound_id = std::fs::metadata(&cfg.socket)
        .map(|m| (m.dev(), m.ino()))
        .ok();

    super::lifecycle::install_signal_handlers();

    // VRAM high-water sampler. Stopped by the same flag the accept loop watches,
    // so a graceful shutdown ends it within one 250 ms slice; a kill ends it with
    // the process. `stats` samples on demand too (`vram::sample`), so the FIRST
    // status after startup already has a number rather than racing this thread.
    super::vram::start_sampler(shutdown.clone());

    // Grab the listener-visible snapshot handle BEFORE the worker takes
    // ownership of the table, and publish an initial (empty) view.
    let residents_view = residents.shared();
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
                        residents,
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
        if shutdown.load(Ordering::Relaxed) || super::lifecycle::signalled() {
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
                if let Err(e) = handle(
                    stream,
                    &cfg,
                    started,
                    &served,
                    &shutdown,
                    &tx,
                    &residents_view,
                    &servable,
                ) {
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
    super::lifecycle::flush_stderr();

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

/// The resident list as the worker last published it.
///
/// A poisoned lock is not fatal here: `stats` is diagnostic, and answering with
/// an empty list is better than dropping the connection. The worker is the only
/// writer, so poisoning means the worker panicked, which the caller will see in
/// the stop reason anyway.
fn residents_snapshot(
    shared: &Arc<Mutex<Vec<super::residents::ResidentInfo>>>,
) -> Vec<super::residents::ResidentInfo> {
    shared.lock().map(|g| g.clone()).unwrap_or_default()
}

/// Read one request, answer it. `ping`/`stats`/`shutdown` inline; `embed` and
/// `score` queued (a model forward never runs on the listener thread).
fn handle(
    mut stream: UnixStream,
    cfg: &Config,
    started: Instant,
    served: &AtomicU64,
    shutdown: &AtomicBool,
    tx: &SyncSender<Job>,
    residents: &Arc<Mutex<Vec<super::residents::ResidentInfo>>>,
    servable: &Arc<Vec<super::residents::ServableModel>>,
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
                    // UNCHANGED MEANING: the configured default. `status`,
                    // `status --fleet`, `stop --all` and the stale-socket gate
                    // read it, so it keeps naming one model. `servable` is the
                    // multi-model answer that lets another model attach.
                    model_id: cfg.model_id.clone(),
                    pid: std::process::id(),
                    uptime_s: started.elapsed().as_secs(),
                    dim: cfg.dim,
                    // Cloning the startup scan is a few short strings; hashing
                    // on the listener thread per request is not.
                    servable: servable.as_ref().clone(),
                    residents: residents_snapshot(residents),
                },
            )
        }
        Ok(Request::Stats) => {
            let _ = stream.set_read_timeout(None);
            // (current, peak) for THIS process. `sample` folds the read into the
            // peak, so `vram_peak_mb` is a number on the first stats call even
            // if the sampler thread has not ticked yet; `null` only when /proc
            // is unreadable, which is not the same answer as 0 MB.
            let (vram_mb, vram_peak_mb) = super::vram::sample();
            worker::reply(
                stream,
                &Response::Stats {
                    pid: std::process::id(),
                    uptime_s: started.elapsed().as_secs(),
                    rss_mb: worker::rss_mb().unwrap_or(0),
                    requests_served: served.load(Ordering::Relaxed),
                    model_id: cfg.model_id.clone(),
                    // A SNAPSHOT, not the live table: `stats` must answer while
                    // a forward is in flight, so it reads the copy the worker
                    // republished after its last job (see `Residents::publish`).
                    residents: residents_snapshot(residents),
                    vram_mb,
                    vram_peak_mb,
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
            texts,
            model_id,
            runtime,
            ..
        }) => {
            // No model-mismatch check here any more. It existed because a
            // daemon held exactly one model, so a request naming another could
            // only mean a reused socket path. Now `model_id` is the DISPATCH
            // KEY: the worker loads the named model or refuses it by name
            // (`Residents::embedder`). Mixing models in one index is still
            // impossible — the client's `model_id` is the artifact hash, and a
            // resident is keyed by exactly that hash.
            //
            // `kind` was validated by the decoder and is carried for diagnostics
            // only; the client already applied the ceremony, so the daemon must
            // not add any (see proto.rs).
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
            match tx.try_send(Job {
                stream,
                task: Task::Embed {
                    texts,
                    model_id,
                    runtime,
                },
            }) {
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
        Ok(Request::Score {
            query,
            documents,
            model_id,
            runtime,
        }) => {
            // Queue it exactly like an embed: the scorer is a MODEL, so it goes
            // through the same serial queue (SPEC §2.1 — one forward in flight
            // ever, across every capability). Answering inline would put a
            // second forward beside the embedder's, which is the measured
            // 0.76x-throughput / +131 MB regression the queue exists to prevent.
            if documents.is_empty() {
                return worker::reply(
                    stream,
                    &Response::error(
                        "score request with no documents",
                        "send at least one (query, document) pair",
                    ),
                );
            }
            match tx.try_send(Job {
                stream,
                task: Task::Score {
                    query,
                    documents,
                    model_id,
                    runtime,
                },
            }) {
                Ok(()) => Ok(()),
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                    anyhow::bail!("embed worker is gone; cannot enqueue the request");
                }
                Err(std::sync::mpsc::TrySendError::Full(job)) => worker::reply(
                    job.stream,
                    &Response::error(
                        "queue is full (32 pending pages) — this daemon is saturated, not broken",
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

#[cfg(test)]
mod tests;
