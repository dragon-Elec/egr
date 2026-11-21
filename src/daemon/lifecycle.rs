//! Daemon process lifecycle: signal flag, readiness probes, log flush.
//!
//! Split out of `daemon/server.rs` when the wire gained `Request::Score`
//! (2026-11-20): that file reached 36,607 B against a 35,840 B cap. The seam is
//! real, not arithmetic — none of this is about accepting connections or
//! handling requests, and `worker.rs` is the only consumer of the signal flag
//! and the flush.
//!
//! Why one process-global flag rather than one per daemon: a signal handler can
//! only touch a `'static` atomic, and there is exactly one signal disposition
//! per process. The test binary runs several daemons in one process, and a
//! shared flag is the honest model there too.

use crate::proto::{self, Request, Response};
use anyhow::Result;
use std::io::Write as _;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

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
pub(crate) fn install_signal_handlers() {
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
