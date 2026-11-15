//! Discovery and lifecycle for `egr serve` (SPEC §7.0): find or spawn the
//! daemon, and the control operations `status`/`serve --stop` need.
//!
//! **Identity without loading.** To name the socket and open the store the
//! client needs `(model_id, dim)` — the same string the daemon will load. Both
//! come from artifact metadata: `stub` is fixed, `f2llm` uses the cached
//! `.egr-identity` file (SPEC §5.5), and `gemma` hashes its two load-bearing
//! files through the same cache. The numbers are a *routing hint*: the daemon
//! still runs the authoritative `verify_artifacts` + identity before any
//! session, and every connection is validated by a `ping` whose `model_id`
//! must match. A stale hint therefore means "fall back in-process", never
//! "use a different model".
//!
//! The `Embedder` itself lives in `super::embed`; this module only constructs
//! one, so a lifecycle change cannot alter how a vector is produced.

use anyhow::{Context, Result};
use std::path::Path;
use std::time::Duration;

use crate::ceremony::Kind;
use crate::daemon::stale::{self, Node};
use crate::embedder::{self, STUB_DIM};
use crate::proto::{self, Request, Response};

use super::embed::RemoteEmbedder;

/// How long `--detach` and auto-spawn wait for the socket to answer `ping`.
/// A cold daemon pays the ~578 ms model load (SPEC §2.1) before it can answer,
/// so 5 s is ~8× the measured cost and still bounded.
const READY_TIMEOUT: Duration = Duration::from_secs(5);

/// The idle window a spawned daemon uses. `--idle` on an explicit `serve` wins;
/// this is only the auto-spawn default from SPEC §7.0.
pub(crate) const SPAWN_IDLE_S: u64 = 300;

/// `(model_id, dim)` for the backend this process would load, resolved WITHOUT
/// loading it.
pub(crate) fn identity() -> Result<(String, u32)> {
    let f2 = embedder::f2llm_dir();
    let f2_ready = f2.join("model_int8.onnx").is_file() && f2.join("tokenizer.json").is_file();
    let gemma = embedder::model_dir();
    let gemma_ready = gemma.join("model_quantized.onnx").is_file()
        && gemma.join("model_quantized.onnx_data").is_file()
        && gemma.join("tokenizer.json").is_file();

    let chosen = match std::env::var("EGR_EMBEDDER").as_deref() {
        Ok("stub") => Kind::Stub,
        Ok("f2llm") => Kind::F2llm,
        Ok("gemma") => Kind::Gemma,
        Ok(other) => {
            anyhow::bail!("EGR_EMBEDDER must be 'stub', 'gemma' or 'f2llm', got '{other}'")
        }
        // Same auto order as `build_embedder` (SPEC §5): f2llm, then gemma,
        // then stub. A client that disagreed here would name the wrong socket.
        Err(_) => {
            if f2_ready {
                Kind::F2llm
            } else if gemma_ready {
                Kind::Gemma
            } else {
                Kind::Stub
            }
        }
    };
    match chosen {
        Kind::Stub => Ok((format!("stub-{STUB_DIM}"), STUB_DIM)),
        Kind::F2llm => {
            anyhow::ensure!(
                f2_ready,
                "F2LLM artifacts are missing from {} — cannot identify the daemon's model",
                f2.display()
            );
            let id = embedder::model_id_for(&f2, &f2.join("model_int8.onnx"))?;
            Ok((id, crate::f2llm::F2LLM_DIM as u32))
        }
        Kind::Gemma => {
            anyhow::ensure!(
                gemma_ready,
                "gemma artifacts are missing from {} — cannot identify the daemon's model",
                gemma.display()
            );
            // Same components `verify_artifacts` hashes for identity: the
            // weights blob and the tokenizer (SPEC §5.5). Through
            // `cached_identity` so the second invocation is a stat, not a
            // 313 MB read. The daemon re-derives this authoritatively before
            // its first session, so a stale cache costs a fallback, not a
            // wrong answer.
            let w = embedder::cached_identity(&gemma.join("model_quantized.onnx_data"))?;
            let t = embedder::cached_identity(&gemma.join("tokenizer.json"))?;
            // Mirrors the 128/256/512/768 gate in `GemmaEmbedder::open_in_timed`;
            // an invalid value is an error on both paths, and a disagreement
            // is caught by the ping's dim comparison.
            let dim = match std::env::var("EGR_MRL_DIM") {
                Ok(v) => v.parse::<u32>().unwrap_or(256),
                Err(_) => 256,
            };
            Ok((format!("gemma-2-q8:{}:{}", &w[..16], &t[..16]), dim))
        }
    }
}

// ---------------------------------------------------------------------------
// Find-or-spawn
// ---------------------------------------------------------------------------

/// True when the caller asked for in-process execution.
pub(crate) fn disabled() -> bool {
    std::env::var_os("EGR_NO_DAEMON").is_some()
}

/// Resolve the socket for the resolved backend, then connect — spawning a
/// daemon if nothing answers. `Err` carries the reason; the caller logs it and
/// runs in-process.
pub(crate) fn connect_or_spawn(explicit_socket: Option<&Path>) -> Result<RemoteEmbedder> {
    let (model_id, dim) = identity().context("resolve model identity")?;
    let socket = crate::daemon::socket::resolve(&model_id, explicit_socket)?;
    match RemoteEmbedder::connect(&socket, &model_id, dim) {
        Ok(c) => return Ok(c),
        Err(e) => {
            // Log at debug-clarity level: this is the normal cold path.
            if !crate::commands::quiet() {
                eprintln!("daemon: {} — starting one", short(&e));
            }
        }
    }
    spawn(&socket, SPAWN_IDLE_S)?;
    RemoteEmbedder::connect(&socket, &model_id, dim)
        .with_context(|| format!("daemon at {} did not come up", socket.display()))
}

/// Spawn a detached `serve` on `socket` and wait (bounded) for `ping`.
pub(crate) fn spawn(socket: &Path, idle_s: u64) -> Result<()> {
    let exe = std::env::current_exe().context("resolve this binary's path for spawn")?;
    let log = crate::daemon::socket::log_path()?;
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log)
        .with_context(|| format!("open {}", log.display()))?;
    let err_file = log_file.try_clone().context("duplicate log handle")?;
    let mut child = std::process::Command::new(&exe)
        // NO `--detach` on the child: the child IS the daemon and must run in
        // the foreground. Passing `--detach` here made the child spawn a
        // child, forever — a fork bomb that only stopped when the box ran out
        // of PIDs. The detach *contract* (stdio to a log, wait for ping) is
        // implemented by this function, not by re-invoking it in the child.
        .arg("serve")
        // `--socket` makes both sides agree even if one of them computes the
        // default path differently (it cannot, but the flag removes the class).
        .arg("--socket")
        .arg(socket)
        .arg("--idle")
        .arg(idle_s.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(err_file))
        .spawn()
        .with_context(|| format!("spawn {} serve", exe.display()))?;
    match crate::daemon::server::wait_ready(socket, READY_TIMEOUT) {
        Ok(()) => Ok(()),
        Err(e) => {
            // A spawned daemon that never answered is a stray process holding a
            // socket and ~290 MB. Kill it; the caller falls back in-process.
            let killed = child.kill().is_ok();
            // Reap it so the process table does not collect a zombie for the
            // rest of this short-lived client.
            match child.wait() {
                Ok(status) => {
                    if !killed && !status.success() {
                        if !crate::commands::quiet() {
                            eprintln!("daemon: spawned process exited {status} without answering");
                        }
                    }
                }
                Err(we) => eprintln!("daemon: could not reap spawned process: {we}"),
            }
            anyhow::bail!(
                "spawned daemon (pid {}) did not answer: {e}{} (log: {})",
                child.id(),
                if killed {
                    "; killed"
                } else {
                    "; could not kill"
                },
                log.display()
            );
        }
    }
}

/// First line of an error chain, capped — the fallback note must stay one line
/// so a machine caller's stderr does not become prose.
pub(super) fn short(e: &anyhow::Error) -> String {
    let s = format!("{e:#}");
    let first = s.lines().next().unwrap_or_default();
    let mut out: String = first.chars().take(200).collect();
    if first.chars().count() > 200 {
        out.push('…');
    }
    out
}

/// `status`'s daemon object (SPEC §7.0): `running:false` is an answer, never an
/// error, so this never returns `Err` for an absent daemon.
pub(crate) fn status_json(explicit_socket: Option<&Path>) -> String {
    let mut socket_display = String::from("null");
    let mut body =
        String::from("{\"running\":false,\"pid\":null,\"uptime_s\":null,\"rss_mb\":null");
    // Report the path even when the daemon is down: it is where one *would* be,
    // and an agent debugging "why is this slow" needs that string.
    let resolved = identity()
        .context("resolve model identity")
        .and_then(|(m, _)| crate::daemon::socket::resolve(&m, explicit_socket));
    match resolved {
        Ok(socket) => {
            socket_display = crate::commands::json_str(&socket.display().to_string());
            match query_stats(&socket) {
                Ok((pid, uptime_s, rss_mb, served)) => {
                    body = format!(
                        "{{\"running\":true,\"pid\":{pid},\"uptime_s\":{uptime_s},\
                         \"rss_mb\":{rss_mb},\"requests_served\":{served}"
                    );
                }
                // "No socket" and "socket with nobody listening" are the NORMAL
                // answers this function exists to report as `running:false`; a
                // warning on every `status` would train people to ignore it.
                // Anything else (permission denied, a malformed reply, a timeout)
                // is unexpected and is said out loud.
                Err(e) if is_absent(&e) => {}
                Err(e) => {
                    if !crate::commands::quiet() {
                        eprintln!("daemon: status probe failed ({})", short(&e));
                    }
                }
            }
        }
        Err(e) => {
            if !crate::commands::quiet() {
                eprintln!("daemon: socket path unknown ({})", short(&e));
            }
        }
    }
    body.push_str(&format!(",\"socket\":{socket_display}}}"));
    body
}

/// True when the failure was a socket deadline (`SO_RCVTIMEO`/`SO_SNDTIMEO`),
/// as opposed to the daemon refusing the work. The timeout arrives as
/// `WouldBlock` on Linux and `TimedOut` elsewhere, wrapped in `proto`'s read
/// context, so the chain has to be searched rather than the top error matched.
pub(crate) fn is_timeout(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        matches!(
            c.downcast_ref::<std::io::Error>().map(|io| io.kind()),
            Some(std::io::ErrorKind::TimedOut) | Some(std::io::ErrorKind::WouldBlock)
        )
    })
}

/// True when the daemon REFUSED the work with its structured busy reply —
/// a capacity signal, not a correctness disagreement (the queue is full;
/// the model is fine, the answer would have been fine, there simply is no
/// lane for it right now). This is deliberately a separate classification
/// from [`is_timeout`]: a timeout means "no answer inside the deadline"
/// (fallback expected but the daemon may still be mid-flight on that page),
/// while a busy refusal means "the daemon answered, immediately, and told
/// us to go away for this page". Both map to the same client action —
/// fall back in-process for that page — but conflating them would misreport
/// *why*: the refusal arrives in milliseconds and must not be logged as a
/// deadline expiry. The marker string is the embedded message in the daemon's
/// refusal (`daemon/server.rs`); it is matched here rather than an error code
/// because the wire protocol carries no numeric codes, and a message the
/// daemon and client both quote in their docs is the honest cross-binary
/// contract available.
pub(crate) fn is_busy(e: &anyhow::Error) -> bool {
    e.chain()
        .any(|c| c.to_string().contains("embed queue is full"))
}

/// True when the error means "there is no daemon", not "something went wrong".
fn is_absent(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        matches!(
            c.downcast_ref::<std::io::Error>().map(|io| io.kind()),
            Some(std::io::ErrorKind::NotFound) | Some(std::io::ErrorKind::ConnectionRefused)
        )
    })
}

fn query_stats(socket: &Path) -> Result<(u32, u64, u64, u64)> {
    let mut stream = std::os::unix::net::UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    proto::write_frame(
        &mut stream,
        proto::encode_request(&Request::Stats).as_bytes(),
    )?;
    let body = proto::read_frame(&mut stream)?;
    match proto::decode_response(&body)? {
        Response::Stats {
            pid,
            uptime_s,
            rss_mb,
            requests_served,
            ..
        } => Ok((pid, uptime_s, rss_mb, requests_served)),
        Response::Error { message, .. } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected stats reply: {other:?}"),
    }
}

/// `serve --stop` (SPEC §7.0): ask the daemon to stop and wait for the socket
/// to go away. Not running is success with a clear message.
pub(crate) fn stop(explicit_socket: Option<&Path>) -> Result<bool> {
    let (model_id, _dim) = identity()?;
    let socket = crate::daemon::socket::resolve(&model_id, explicit_socket)?;
    let mut stream = match std::os::unix::net::UnixStream::connect(&socket) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        // A refused node is not proof of a corpse: it is also the answer
        // during a daemon's bind→listen window (server.rs's `bind` raced
        // exactly this, 2026-11-15: two daemons ended up listening on one
        // path string with distinct inodes). The same age gate decides: an
        // OLD refused node is stale and removed (crash cleanup, unchanged),
        // a YOUNG one is presumed starting and left alone.
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
            match stale::classify(&socket)? {
                // The gate's probe answered where our connect refused: a
                // daemon took the path in the gap. Reach for it ONCE more —
                // no loop, the second answer is reported, never chased.
                Node::Live => match std::os::unix::net::UnixStream::connect(&socket) {
                    Ok(s) => s,
                    Err(e) => anyhow::bail!(
                        "a daemon appeared at {} between the refusal and the probe but \
                         cannot be reached ({e}) — try again",
                        socket.display()
                    ),
                },
                Node::Stale => {
                    eprintln!(
                        "note: {} is a stale socket (no listener); removing it",
                        socket.display()
                    );
                    match std::fs::remove_file(&socket) {
                        Ok(()) => return Ok(false),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                        Err(e) => {
                            return Err(e).with_context(|| format!("remove {}", socket.display()));
                        }
                    }
                }
                Node::Starting { age } => {
                    eprintln!(
                        "note: a daemon appears to be starting at {} (node {} ms old, nothing \
                         listening yet) — leaving the socket alone",
                        socket.display(),
                        age.as_millis()
                    );
                    return Ok(false);
                }
                Node::NotSocket => anyhow::bail!(
                    "{} is not a socket (nothing answers there) — refusing to remove it; \
                     move it or pass a different --socket",
                    socket.display()
                ),
            }
        }
        Err(e) => return Err(e).with_context(|| format!("connect {}", socket.display())),
    };
    if let Err(e) = (|| -> Result<()> {
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        proto::write_frame(
            &mut stream,
            proto::encode_request(&Request::Shutdown).as_bytes(),
        )?;
        let body = proto::read_frame(&mut stream)?;
        match proto::decode_response(&body)? {
            Response::Shutdown { ok: true } => Ok(()),
            Response::Shutdown { ok: false } => anyhow::bail!("daemon refused to stop"),
            Response::Error { message, hint } => anyhow::bail!("{message} — {hint}"),
            other => anyhow::bail!("unexpected shutdown reply: {other:?}"),
        }
    })() {
        anyhow::bail!("{} — the daemon is still running", short(&e));
    }
    // Wait for the process to actually go: the socket disappearing is the
    // observable that matters (a connect after removal cannot reach it).
    let deadline = std::time::Instant::now() + READY_TIMEOUT;
    while std::time::Instant::now() < deadline {
        if !socket.exists() {
            return Ok(true);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    anyhow::bail!(
        "daemon acknowledged shutdown but {} still exists after {}s — it will finish its \
         current call and clean up",
        socket.display(),
        READY_TIMEOUT.as_secs()
    )
}
