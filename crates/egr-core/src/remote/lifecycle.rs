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
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::daemon::stale::{self, Node};
use crate::proto::{self, Request, Response};

use super::embed::RemoteEmbedder;

/// How long auto-spawn waits for the socket to answer `ping`.
/// A cold daemon pays the ~578 ms model load (SPEC §2.1) before it can answer,
/// so 5 s is ~8× the measured cost and still bounded. It also bounds what a
/// CLIENT will wait before falling back in-process, which is why auto-spawn
/// never asks for a warmed daemon (see [`spawn`]).
const READY_TIMEOUT: Duration = Duration::from_secs(5);

/// How long `--detach` waits when it asked the child to warm the judge.
///
/// Warming is deliberately NOT inside [`READY_TIMEOUT`]: measured 2026-11-24 on
/// Vulkan, a cold daemon spends 1,457-1,649 ms loading hs1 and then **5,024 ms**
/// on its first forward (pipeline specialisation for the 40-pair shape), so a
/// warmed daemon answers `ping` at ~6.7 s — past the client's 5 s budget. 30 s
/// is that measurement with a 4x margin for a loaded box, and `--detach` is an
/// explicit request from a human or a unit file, not a user's half-pressed
/// Enter.
const READY_TIMEOUT_WARM: Duration = Duration::from_secs(30);

/// The idle window a spawned daemon uses. `--idle` on an explicit `serve` wins;
/// this is only the auto-spawn default from SPEC §7.0.
pub(crate) const SPAWN_IDLE_S: u64 = 300;

/// `(model_id, dim)` for the model this process would load, resolved WITHOUT
/// loading it.
///
/// Delegates to `infer::identity`, which reads the MODEL REGISTRY: the client
/// and `egr serve` therefore share one resolution order and one identity
/// derivation, and adding a model cannot leave this function naming the wrong
/// socket. Everything the old body did by hand (artifact probes, the gemma
/// two-hash identity, the MRL dim override) now lives on the registry entry's
/// `identity` fn.
pub(crate) fn identity(runtime: crate::infer::RuntimeKind) -> Result<(String, u32)> {
    crate::infer::identity_with(runtime)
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
pub(crate) fn connect_or_spawn(
    explicit_socket: Option<&Path>,
    runtime: crate::infer::RuntimeKind,
) -> Result<RemoteEmbedder> {
    let (model_id, dim) = identity(runtime).context("resolve model identity")?;
    // ONE socket for every model and both runtimes: the daemon is
    // multi-model now, so the path cannot be named after one of the things it
    // serves. `model_id` still rides in the protocol and is checked per
    // request (see `daemon::socket::resolve` for why the parameter is gone).
    let socket = crate::daemon::socket::resolve(explicit_socket)?;
    match RemoteEmbedder::connect(&socket, &model_id, dim, runtime) {
        Ok(c) => return Ok(c),
        Err(e) => {
            // Log at debug-clarity level: this is the normal cold path.
            if !crate::commands::quiet() {
                eprintln!("daemon: {} — starting one", short(&e));
            }
        }
    }
    // Not warmed: this is a client waiting on its own query (see the note in
    // `ensure_running`).
    spawn(&socket, SPAWN_IDLE_S, false)?;
    RemoteEmbedder::connect(&socket, &model_id, dim, runtime)
        .with_context(|| format!("daemon at {} did not come up", socket.display()))
}

/// Make sure SOME daemon answers on `socket`, spawning one if none does.
///
/// Used by the judge seat, which needs a live daemon but not an *embedder*
/// identity: `connect_or_spawn` resolves the index model first, and a scorer
/// has no business opening the embedder's artifacts just to check liveness.
///
/// **Auto-spawn is the anti-flood device, not a nicety** (restored 2026-11-26
/// after one day without it): with no daemon every `quick` pays the judge's
/// load and first forward — measured 5,628 / 8,154 / 10,494 ms on hs1-Vulkan
/// against 176 ms warm. The one-shot child in `judge::open` is the FALLBACK for
/// a spawn that cannot happen, never the default.
pub(crate) fn ensure_running(socket: &Path) -> Result<()> {
    if ping_ok(socket) {
        return Ok(());
    }
    // `warm: false` on purpose. This is the path a user's FIRST query takes,
    // and it must return inside `READY_TIMEOUT`; warming takes ~6.7 s on
    // Vulkan, so asking for it here would time the spawn out and kill the
    // child — strictly worse than the cold query it was meant to speed up.
    // The first query pays the load itself and everything after it is warm
    // either way; `--detach` is the explicit request for a warmed daemon.
    spawn(socket, SPAWN_IDLE_S, false)
}

/// One bounded `Ping`. Any failure means "not running", which is the cold path.
fn ping_ok(socket: &Path) -> bool {
    (|| -> Result<()> {
        let mut s = std::os::unix::net::UnixStream::connect(socket)?;
        s.set_read_timeout(Some(Duration::from_millis(500)))?;
        let body = crate::proto::encode_request(&crate::proto::Request::Ping);
        crate::proto::write_frame(&mut s, body.as_bytes())?;
        let _ = crate::proto::read_frame(&mut s)?;
        Ok(())
    })()
    .is_ok()
}

/// Spawn a detached `serve` on `socket` and wait (bounded) for `ping`.
///
/// `warm` decides whether the child pre-loads the judge AND which readiness
/// timeout applies: `--detach` asks for a warm daemon and waits
/// [`READY_TIMEOUT_WARM`], auto-spawn refuses it and waits [`READY_TIMEOUT`].
pub(crate) fn spawn(socket: &Path, idle_s: u64, warm: bool) -> Result<()> {
    // NOT `current_exe()`: the front end executes `egr-gpu`, so a spawn that
    // re-invoked this binary would fork `egr serve` into itself forever. The one
    // resolver lives in `daemon::binary`.
    let exe = crate::daemon::binary::path()
        .context("resolve the daemon binary for spawn")?;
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
        // Spelled out rather than defaulted: the child's default is to warm,
        // and a client-driven spawn must never pay that inside its own budget.
        .args(if warm { &[][..] } else { &["--no-warm"][..] })
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(err_file))
        .spawn()
        .with_context(|| format!("spawn {} serve", exe.display()))?;
    let timeout = if warm { READY_TIMEOUT_WARM } else { READY_TIMEOUT };
    match crate::daemon::lifecycle::wait_ready(socket, timeout) {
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
pub(crate) fn short(e: &anyhow::Error) -> String {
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
    // No identity needed to FIND the daemon: one socket per user, so a status
    // query works even when this client's model artifacts are missing — which
    // is exactly when an operator most wants to ask what the daemon holds.
    let resolved = crate::daemon::socket::resolve(explicit_socket).context("resolve socket");
    match resolved {
        Ok(socket) => {
            socket_display = crate::commands::json_str(&socket.display().to_string());
            match query_stats(&socket) {
                Ok(s) => {
                    // `vram_mb` rides beside `rss_mb` because the two answer
                    // different questions about the same process: RSS is where
                    // the weights live when nothing is on the card, VRAM is
                    // what the card holds instead. `null` = /proc unreadable;
                    // 0 = a daemon that opened no GPU (a real answer).
                    let rows: Vec<String> = s.residents.iter().map(|r| r.to_json()).collect();
                    // NO closing brace here: `socket` is appended below and closes
                    // the object. Emitting one here put `socket` OUTSIDE `daemon` and
                    // left a stray `}`, so `status --json` was unparseable exactly when
                    // a daemon was running (found 2026-11-22 by the MCP lane; the
                    // absent-daemon test asserted brace balance and the live one did
                    // not, which is how it survived).
                    body = format!(
                        "{{\"running\":true,\"pid\":{},\"uptime_s\":{},\
                         \"rss_mb\":{},\"requests_served\":{},\
                         \"vram_mb\":{},\"vram_peak_mb\":{},\
                         \"residents\":[{}]",
                        s.pid,
                        s.uptime_s,
                        s.rss_mb,
                        s.requests_served,
                        proto::opt_u64(s.vram_mb),
                        proto::opt_u64(s.vram_peak_mb),
                        rows.join(",")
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

/// Full stats answer of one daemon, as `status --fleet` and `serve --stop
/// --all` need it: the `stats` control op's fields plus the socket path.
///
/// `model_id` is the id the daemon's `ping` reports — which is a leftover of
/// the single-model era and means nothing once a daemon holds several. It is
/// kept ONLY as `default_model_id`, and only for the `--stop --all` line that
/// names a daemon before stopping it. The fleet JSON drops it: `status`'s own
/// `daemon` object has no such field, and two commands disagreeing about what
/// a daemon holds is exactly the bug this replaces.
#[derive(Debug)]
pub(crate) struct DaemonInfo {
    pub pid: u32,
    pub uptime_s: u64,
    pub rss_mb: u64,
    pub requests_served: u64,
    /// MiB the daemon holds in VRAM right now (`None` = `/proc` unreadable).
    /// Distinct from 0: a stub daemon holds none, which is an answer.
    pub vram_mb: Option<u64>,
    /// The daemon's own high-water mark since startup.
    pub vram_peak_mb: Option<u64>,
    /// The `ping` identity, kept for the human `--stop --all` line only.
    /// Never printed as JSON — see `json_obj`.
    pub default_model_id: String,
    pub socket: PathBuf,
    /// One entry per resident model. Empty is normal: the daemon loads on
    /// demand, so a freshly started one holds nothing.
    pub residents: Vec<crate::daemon::residents::ResidentInfo>,
}

impl DaemonInfo {
    /// The `--json` object for one fleet entry: the field order matches the
    /// per-root `status` daemon object (running/pid/uptime_s/rss_mb/
    /// requests_served/vram_mb/vram_peak_mb) plus `socket` and `residents`, so
    /// a parser that already reads `status`'s `daemon` needs only the new keys.
    pub(crate) fn json_obj(&self, socket: &Path) -> String {
        let rows: Vec<String> = self.residents.iter().map(|r| r.to_json()).collect();
        // No daemon-level `model_id`: the daemon holds a SET of models, and
        // `residents` is the only honest answer to "what is in there". This
        // matches `status`'s `daemon` object field-for-field.
        format!(
            "{{\"running\":true,\"pid\":{},\"uptime_s\":{},\"rss_mb\":{},\"requests_served\":{},\"vram_mb\":{},\"vram_peak_mb\":{},\"socket\":{},\"residents\":[{}]}}",
            self.pid,
            self.uptime_s,
            self.rss_mb,
            self.requests_served,
            proto::opt_u64(self.vram_mb),
            proto::opt_u64(self.vram_peak_mb),
            crate::commands::json_str(&socket.display().to_string()),
            rows.join(",")
        )
    }
}

/// One daemon's `stats` reply, as `status` and `--stop --all` read it.
///
/// A named struct rather than an eight-tuple: the VRAM pair pushed the tuple
/// past the point where a reader can tell the fields apart, and the callers
/// already name every field they use.
struct Stats {
    pid: u32,
    uptime_s: u64,
    rss_mb: u64,
    requests_served: u64,
    default_model_id: String,
    residents: Vec<crate::daemon::residents::ResidentInfo>,
    vram_mb: Option<u64>,
    vram_peak_mb: Option<u64>,
}

fn query_stats(socket: &Path) -> Result<Stats> {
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
            model_id,
            residents,
            vram_mb,
            vram_peak_mb,
        } => Ok(Stats {
            pid,
            uptime_s,
            rss_mb,
            requests_served,
            default_model_id: model_id,
            residents,
            vram_mb,
            vram_peak_mb,
        }),
        Response::Error { message, .. } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected stats reply: {other:?}"),
    }
}

/// The fleet scan (SPEC §7.0, fleet observability): every `*.sock` node in
/// the default socket dirs, probed with the `stats` CONTROL op — answered on
/// the daemon's listener thread, so it costs no queue wait even under load
/// (SPEC §7.0's rule that `status` must not wait behind an index batch).
///
/// **A read, and nothing else.** Nodes are listed, never removed: a refused
/// node may be a daemon between `bind()` and `listen()` (the 2026-11-15 race
/// behind `stale.rs`'s age gate), and a scan that unlinked would be a read
/// that destroys state. The node is reported as `None` (`"not answering"`);
/// the next `serve --stop`/bind owns any decision about it.
///
/// A `Some` entry with `None` stats is a node that exists but did not answer
/// `stats`; the socket path is kept so the report can name it.
pub(crate) fn scan_fleet() -> Vec<(PathBuf, Option<DaemonInfo>)> {
    scan_fleet_dirs(&crate::daemon::socket::fleet_dirs())
}

/// The scan over an explicit dir list — the seam the unit tests drive, so
/// the directory-candidate rule (both XDG and /tmp, plus the test override)
/// and the probe rule stay independently testable.
pub(crate) fn scan_fleet_dirs(dirs: &[PathBuf]) -> Vec<(PathBuf, Option<DaemonInfo>)> {
    let mut out: Vec<(PathBuf, Option<DaemonInfo>)> = Vec::new();
    for dir in dirs {
        // Unreadable dir: report nothing for it, loudly — a fleet list that
        // silently dropped a directory would under-report what is eating
        // RAM, the exact question this scan exists to answer.
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                if !crate::commands::quiet() {
                    eprintln!(
                        "fleet: cannot list {} ({}) — daemons there are not reported",
                        dir.display(),
                        short(&anyhow::Error::new(e))
                    );
                }
                continue;
            }
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map(|e| e != "sock").unwrap_or(true) {
                continue;
            }
            match query_stats(&path) {
                Ok(s) => {
                    out.push((
                        path.clone(),
                        Some(DaemonInfo {
                            pid: s.pid,
                            uptime_s: s.uptime_s,
                            rss_mb: s.rss_mb,
                            requests_served: s.requests_served,
                            vram_mb: s.vram_mb,
                            vram_peak_mb: s.vram_peak_mb,
                            default_model_id: s.default_model_id,
                            residents: s.residents,
                            socket: path,
                        }),
                    ));
                }
                // Skip with a note, never a failure: a refused/young node may
                // be a starting daemon (stale.rs's grace), a corpse, or
                // someone's file that happens to end in .sock — the scan decides nothing.
                Err(e) => {
                    if !crate::commands::quiet() {
                        eprintln!(
                            "fleet: {} not answering ({}) — left alone",
                            path.display(),
                            short(&e)
                        );
                    }
                    out.push((path, None));
                }
            }
        }
    }
    out
}

/// `serve --stop --all` (SPEC §7.0): ask EVERY answered fleet daemon to stop
/// and wait for each socket to go. Reuses [`stop`] per daemon — one request,
/// one bounded wait — so the drain semantics stay identical to stopping one.
///
/// Nodes that did not answer are skipped (see [`scan_fleet`]): a refused node
/// may be mid-start, and `stop` on it is the gate's decision to make, made by
/// the per-model `serve --stop`, not by a fleet sweep. A daemon whose stop
/// fails is reported as `StopOutcome::Failed` and the sweep continues — one
/// wedged daemon must not shield the others from being stopped.
#[derive(Debug)]
pub(crate) enum StopAllOutcome {
    /// The daemon acknowledged shutdown and its socket went away.
    Stopped,
    /// It answered stats but refused the stop: the sweep continues, the
    /// caller reports the message.
    Failed(String),
    /// Skipped without a stop attempt (did not answer stats).
    NotAnswering,
}

pub(crate) fn stop_all(quiet: bool) -> Vec<(PathBuf, StopAllOutcome)> {
    stop_all_dirs(&crate::daemon::socket::fleet_dirs(), quiet)
}

/// The sweep over an explicit dir list — the seam the unit tests drive, so
/// a test sweep can never touch the developer's real `/tmp/egr-<uid>`
/// daemons (the same isolation rule `EGR_TEST_FLEET_DIRS` gives the scan).
pub(crate) fn stop_all_dirs(dirs: &[PathBuf], quiet: bool) -> Vec<(PathBuf, StopAllOutcome)> {
    let fleet = scan_fleet_dirs(dirs);
    let mut out: Vec<(PathBuf, StopAllOutcome)> = Vec::new();
    for (socket, info) in fleet {
        let Some(info) = info else {
            out.push((socket, StopAllOutcome::NotAnswering));
            continue;
        };
        // Printing what is about to be stopped BEFORE asking it — even for
        // one daemon — follows the same no-guessing rule as `drop`: a
        // destructive request must be confirmable against what was reported.
        if !quiet {
            eprintln!(
                "serve: stopping {} (model {}, pid {}, rss {} MB, {} requests)",
                info.socket.display(),
                info.default_model_id,
                info.pid,
                info.rss_mb,
                info.requests_served
            );
        }
        let outcome = match stop(Some(&info.socket)) {
            Ok(true) => StopAllOutcome::Stopped,
            // `Ok(false)` cannot happen for an answered socket: it means the
            // node vanished between stats and shutdown, which `stop` reports
            // as a NotFound/bail through this same path — treat it as
            // "already gone", which is the requested end state.
            Ok(false) => StopAllOutcome::Stopped,
            Err(e) => StopAllOutcome::Failed(short(&e)),
        };
        out.push((info.socket, outcome));
    }
    out
}

/// `serve --stop` (SPEC §7.0): ask the daemon to stop and wait for the socket
/// to go away. Not running is success with a clear message.
pub(crate) fn stop(explicit_socket: Option<&Path>) -> Result<bool> {
    // Deliberately identity-free: stopping the daemon must not depend on this
    // shell having the model artifacts that daemon happens to serve.
    let socket = crate::daemon::socket::resolve(explicit_socket)?;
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
