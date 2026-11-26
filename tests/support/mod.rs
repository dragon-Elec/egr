//! Cleanup for fixtures that spawn a REAL daemon: kill by pid, never by asking.
//!
//! Tests used to end with `let _ = Command::new(exe).args(["serve", "--stop",
//! "--socket"]).arg(&sock).output()` — a *request* whose failure was discarded,
//! which is the `let _ =`-on-a-`Result` shape constraint 6 forbids. When it
//! failed the daemon survived holding ~295 MB RSS and, with the burn judge,
//! ~880 MB of VRAM, and nothing could list it: `status --fleet` scanned only the
//! default dirs, so a daemon on a private `XDG_RUNTIME_DIR` was invisible
//! (DISPATCH-GPU-PIPELINE §1, measured 2026-11-25). `/tmp/opencode/t1c.sock`
//! was still on disk when that was written.
//!
//! So: the guard is the cleanup, and it is unconditional — SIGKILL the pid the
//! daemon reports, wait for `/proc/<pid>` to go, then unlink the node we own.
//! `serve --stop` may still be used by a test that is asserting the graceful
//! path; it is no longer what guarantees the cleanup.
//!
//! Shared by `tests/serve.rs`, `tests/gpu_refusal.rs` and
//! `tests/daemon_cleanup.rs` through `mod support;`.

#![allow(dead_code)] // each test binary uses a different subset

use std::io::{Read as _, Write as _};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Duration, Instant};

const SIGKILL: i32 = 9;

/// `kill(2)`, the way `daemon/socket.rs` reaches `geteuid`: std has no
/// kill-by-pid and no `Child` exists for a `--detach`ed daemon.
fn kill_pid(pid: u32) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    // SAFETY: `kill` has no preconditions and no pointer crosses it. A pid that
    // has already exited makes it fail with ESRCH, which is the end state.
    unsafe { kill(pid as i32, SIGKILL) };
}

fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// The daemon's pid, asked over its own socket exactly as `status` does.
/// `None` when nothing answers — the node is then a corpse and only the unlink
/// is left to do.
fn stats_pid(socket: &Path) -> Option<u32> {
    let mut stream = UnixStream::connect(socket).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    let body = b"{\"op\":\"stats\"}";
    stream.write_all(&(body.len() as u32).to_be_bytes()).ok()?;
    stream.write_all(body).ok()?;
    stream.flush().ok()?;
    let mut len = [0u8; 4];
    stream.read_exact(&mut len).ok()?;
    let n = u32::from_be_bytes(len) as usize;
    let mut text = vec![0u8; n];
    stream.read_exact(&mut text).ok()?;
    let text = String::from_utf8_lossy(&text);
    // Deliberately a text scan: this is a test helper, and the wire format's
    // own reader is private to the crate. `"pid":` appears once in a stats
    // reply (the resident rows carry `model`, `kind`, `runtime`, `idle_s`).
    let start = text.find("\"pid\":")? + "\"pid\":".len();
    let digits: String = text[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// True when `pid` is an egr daemon — the check that keeps a stray pid from
/// turning a cleanup into a kill of something else.
///
/// BOTH names: since 2026-11-26 the daemon is the separate `egr-gpu` binary
/// (`egr serve` execs it), so its argv[0] ends with `egr-gpu`. `"egr-gpu"` does
/// not end with `"egr"`, so the old one-name check refused to kill the very
/// process this guard exists to remove — measured 2026-11-26 as
/// "the detached daemon must be killed by its pid".
fn is_egr(pid: u32) -> bool {
    std::fs::read(format!("/proc/{pid}/cmdline"))
        .map(|b| {
            b.split(|c| *c == 0)
                .any(|arg| arg.ends_with(b"egr") || arg.ends_with(b"egr-gpu"))
        })
        .unwrap_or(false)
}

/// A daemon this fixture started. Dropping it leaves no process and no socket.
pub struct DaemonGuard {
    socket: PathBuf,
    /// Set when the fixture spawned the daemon in the foreground: then it is
    /// our child and must be reaped with `wait()`, not just killed (a killed
    /// child stays a zombie, i.e. still in `/proc`).
    child: Option<Child>,
    pid: Option<u32>,
}

impl DaemonGuard {
    /// For a daemon started with `serve --detach`: the pid is learned from the
    /// socket, and the caller has no `Child`.
    pub fn attach(socket: impl Into<PathBuf>) -> Self {
        let socket = socket.into();
        let pid = stats_pid(&socket);
        DaemonGuard {
            socket,
            child: None,
            pid,
        }
    }

    /// For a daemon spawned in the foreground: the pid is the child's.
    pub fn own(child: Child, socket: impl Into<PathBuf>) -> Self {
        let pid = Some(child.id());
        DaemonGuard {
            socket: socket.into(),
            child: Some(child),
            pid,
        }
    }

    pub fn socket(&self) -> &Path {
        &self.socket
    }

    pub fn pid(&self) -> Option<u32> {
        self.pid
    }
}

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        // 1. Our own child: SIGKILL + wait, so no zombie keeps the pid alive.
        if let Some(mut child) = self.child.take() {
            if let Err(e) = child.kill() {
                // `InvalidInput`/`ESRCH` is the already-dead end state; anything
                // else is worth naming, because a surviving daemon is invisible.
                if e.kind() != std::io::ErrorKind::InvalidInput {
                    eprintln!("daemon guard: kill of {} failed: {e}", child.id());
                }
            }
            let _ = child.wait();
        }
        // 2. A detached daemon: kill the pid it reported, but only if that pid
        //    is still an egr process (a recycled pid must not be a casualty).
        if let Some(pid) = self.pid.or_else(|| stats_pid(&self.socket)) {
            if alive(pid) && is_egr(pid) {
                kill_pid(pid);
                let deadline = Instant::now() + Duration::from_secs(5);
                while alive(pid) && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                if alive(pid) {
                    eprintln!("daemon guard: pid {pid} survived SIGKILL");
                }
            }
        }
        // 3. The node. A killed daemon cannot remove its own socket, so the
        //    fixture that killed it owns the unlink (A3: /tmp must not fill up).
        match std::fs::remove_file(&self.socket) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => eprintln!(
                "daemon guard: could not unlink {}: {e}",
                self.socket.display()
            ),
        }
    }
}

/// Reap every `<sub>/egr/daemon.sock` under `root`, one level deep — the shape
/// `tests/serve.rs` builds (a test's `rt` and `rt2`). Kills first, unlinks
/// after, and never fails the test: cleanup runs during unwind too.
pub fn reap_sockets_under(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let sock = entry.path().join("egr").join("daemon.sock");
        if sock.exists() {
            // Constructing the guard is what kills it: Drop does the work.
            drop(DaemonGuard::attach(&sock));
        }
    }
}
