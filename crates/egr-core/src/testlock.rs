//! Test-only serialization for process-global state.
//!
//! `cargo test` runs every test in one process, in parallel threads. The daemon
//! tests must set `EGR_NO_DAEMON` / `EGR_EMBEDDER` / `EGR_SOCKET`, which are
//! process-global — one test's environment is every concurrent test's
//! environment. Without a lock, `no_daemon_forces_the_in_process_path` flips the
//! flag under a neighbour that expects a live daemon, and the neighbour fails
//! intermittently. That is a *test* bug, but a flaky test is worse than none:
//! it teaches people to rerun instead of read.
//!
//! One lock, taken by every test that mutates or depends on those variables.
//! Tests that only *read* the environment through the code under test
//! (`build_embedder`, `identity`, `select`) take it too, because "read" is a
//! dependency on the writer.
//!
//! It is a READ/WRITE lock, not a mutex, and the split is not decoration: the
//! four `locator_wiring_tests` that drive `quick::run` over the probe corpus
//! cost 18.7 s / 5.7 s / … each (they load the hs1 scorer in-process). Taking an
//! exclusive lock in all of them serialised ~30 s of work against every other
//! env-dependent test and doubled the suite: **50 s → 101 s** (measured twice,
//! `cargo test --release --bin egr`, 2026-11-24). Readers only need to exclude
//! WRITERS, so they share (`env_shared`) and the suite is back to its old
//! wall-clock. A test that calls `set_var` itself must take `env()`.
//!
//! Poisoning is treated as "the previous holder panicked": its env writes are
//! exactly as relevant either way, so the lock is recovered rather than
//! cascading one failure into every other test.
//!
//! # The developer's socket is not a test fixture
//!
//! `$XDG_RUNTIME_DIR/egr` is where the user's own daemon lives (SPEC §7.0). A
//! test that resolves the DEFAULT socket creates that directory and, with
//! `egr-gpu` beside the test binary, can leave a real daemon in it — measured
//! 2026-11-26: suites left 420-935 MB daemons on the developer's socket that had
//! to be found and killed by hand, and one unit test had a `remove_dir_all` on
//! that very directory. So:
//!
//! - [`PrivateRuntime`] swaps `XDG_RUNTIME_DIR` (and `EGR_SOCKET`) for a temp
//!   dir, restores them on drop, and every unit test that reaches the default
//!   path goes through it;
//! - the lock guards check on release that the real directory's inode/mtime has
//!   not moved, and fail the test that observes the change. The check is
//!   captured once at the first lock acquisition, before any test can swap the
//!   environment, so it is the state the developer left.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

fn lock() -> &'static RwLock<()> {
    static L: OnceLock<RwLock<()>> = OnceLock::new();
    L.get_or_init(|| RwLock::new(()))
}

// ---------------------------------------------------------------------------
// The developer's runtime dir, watched but never written
// ---------------------------------------------------------------------------

/// Inode + mtime of a directory. `None` = absent, which is a state in its own
/// right: a test that CREATES the developer's `egr/` must fail as loudly as one
/// that moves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirState {
    ino: u64,
    mtime_s: i64,
    mtime_ns: i64,
}

struct RealDir {
    path: PathBuf,
    state: Option<DirState>,
}

fn read_state(path: &Path) -> Option<DirState> {
    use std::os::unix::fs::MetadataExt as _;
    let md = std::fs::metadata(path).ok()?;
    Some(DirState {
        ino: md.ino(),
        mtime_s: md.mtime(),
        mtime_ns: md.mtime_nsec(),
    })
}

/// `$XDG_RUNTIME_DIR/egr`, or the `/tmp/egr-<uid>` fallback `socket::resolve`
/// uses when XDG is unusable. Read-only by construction.
fn resolve_real_dir() -> PathBuf {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(rt) if !rt.is_empty() => PathBuf::from(rt).join("egr"),
        _ => {
            use std::os::unix::fs::MetadataExt as _;
            let uid = std::fs::metadata("/proc/self").map(|m| m.uid()).unwrap_or(0);
            PathBuf::from(format!("/tmp/egr-{uid}"))
        }
    }
}

/// The snapshot, taken at the FIRST lock acquisition. Initialising it here (and
/// not at `PrivateRuntime::install`) matters: the first lock-taker always sees
/// the environment the developer started the suite with, because a swap can
/// only happen while holding the writer lock.
fn real_dir() -> &'static RealDir {
    static REAL: OnceLock<RealDir> = OnceLock::new();
    REAL.get_or_init(|| {
        let path = resolve_real_dir();
        let state = read_state(&path);
        RealDir { path, state }
    })
}

/// Report a change ONCE per process: a leak would otherwise fail every later
/// test and bury the first, honest signal.
fn assert_real_dir_untouched(where_: &str) {
    let real = real_dir();
    let now = read_state(&real.path);
    if now == real.state {
        return;
    }
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if REPORTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let test = std::thread::current()
        .name()
        .unwrap_or("<unnamed test>")
        .to_string();
    panic!(
        "the developer's runtime dir {} changed during the unit-test run \
         ({:?} -> {:?}, observed by `{test}` while {where_}): a test resolved or \
         removed the default socket instead of testlock::PrivateRuntime. A real \
         daemon lives there (SPEC §7.0); if no test did this, a daemon was \
         started on the box during the run",
        real.path.display(),
        real.state,
        now
    );
}

// ---------------------------------------------------------------------------
// Guards
// ---------------------------------------------------------------------------

/// Serialize as a WRITER on the process environment: for any test that calls
/// `set_var`/`remove_var` on an `EGR_*` variable. Hold the guard for the whole
/// test body that depends on it, not just the `set_var` call.
pub(crate) fn env() -> EnvWriter {
    let guard = lock().write().unwrap_or_else(|poison| poison.into_inner());
    // Snapshot first: this is the last moment the environment is guaranteed to
    // be the developer's own.
    real_dir();
    EnvWriter { _guard: guard }
}

/// Serialize as a READER: for a test that does not write the environment but
/// reaches code that reads it. Shares with other readers, excluded by writers —
/// which is the whole dependency. Hold it for the body: the guarantee is that
/// no writer runs while the test's env-dependent code is executing.
pub(crate) fn env_shared() -> EnvReader {
    let guard = lock().read().unwrap_or_else(|poison| poison.into_inner());
    real_dir();
    EnvReader { _guard: guard }
}

pub(crate) struct EnvWriter {
    _guard: RwLockWriteGuard<'static, ()>,
}
pub(crate) struct EnvReader {
    _guard: RwLockReadGuard<'static, ()>,
}

impl Drop for EnvWriter {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            assert_real_dir_untouched("holding the writer lock");
        }
    }
}

impl Drop for EnvReader {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            assert_real_dir_untouched("holding the reader lock");
        }
    }
}

// ---------------------------------------------------------------------------
// Hermetic env pins
// ---------------------------------------------------------------------------

/// Hold the writer lock and pin one variable for the test's lifetime, restoring
/// the previous value (or removing it) on drop.
///
/// The primitive the ad-hoc `set_var` / `remove_var` pairs should have been:
/// those left the value set for whichever test ran next, and a forgotten
/// restore is invisible until a neighbour fails.
pub(crate) struct VarGuard {
    _guard: RwLockWriteGuard<'static, ()>,
    name: &'static str,
    prev: Option<OsString>,
}

impl Drop for VarGuard {
    fn drop(&mut self) {
        match &self.prev {
            // SAFETY: the writer lock is still held (field drops after this).
            Some(v) => unsafe { std::env::set_var(self.name, v) },
            None => unsafe { std::env::remove_var(self.name) },
        }
        if !std::thread::panicking() {
            assert_real_dir_untouched("holding the writer lock");
        }
    }
}

/// `EGR_NO_DAEMON=1` for the test's lifetime, with the writer lock held.
///
/// Needed by `quick` tests that pin the judge to the embedder arm: that arm
/// calls `backend::select(None)`, which SPAWNS a daemon when no flag says
/// otherwise — measured 2026-11-26 as an `egr-gpu serve` left on
/// `$XDG_RUNTIME_DIR/egr/daemon.sock` by a lib run. A private runtime dir would
/// only move the daemon; this is what stops one existing.
pub(crate) fn no_daemon() -> VarGuard {
    pin("EGR_NO_DAEMON", "1")
}

/// Generic form of [`no_daemon`]: writer lock, set, restore on drop.
pub(crate) fn pin(name: &'static str, value: &str) -> VarGuard {
    let guard = lock().write().unwrap_or_else(|poison| poison.into_inner());
    // Snapshot the developer's dir before the caller can change anything.
    real_dir();
    let prev = std::env::var_os(name);
    // SAFETY: the writer lock is held for the guard's whole life.
    unsafe { std::env::set_var(name, value) };
    VarGuard {
        _guard: guard,
        name,
        prev,
    }
}

// ---------------------------------------------------------------------------
// PrivateRuntime
// ---------------------------------------------------------------------------

fn nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// A private `XDG_RUNTIME_DIR` for one unit test.
///
/// **The caller must hold [`env()`]** (the writer lock): this writes
/// process-global variables, and a reader running concurrently would resolve a
/// socket under a directory that is about to disappear.
pub(crate) struct PrivateRuntime {
    dir: PathBuf,
    prev_xdg: Option<OsString>,
    prev_socket: Option<OsString>,
}

impl PrivateRuntime {
    pub(crate) fn install(tag: &str) -> PrivateRuntime {
        let dir = std::env::temp_dir().join(format!(
            "egr-unit-{tag}-{}-{}",
            std::process::id(),
            nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create the unit-test runtime dir");
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
                .expect("chmod 0700 the unit-test runtime dir");
        }
        let prev_xdg = std::env::var_os("XDG_RUNTIME_DIR");
        let prev_socket = std::env::var_os("EGR_SOCKET");
        // SAFETY: the caller holds the writer lock (see the type docs); the
        // read/write lock serialises every reader and writer of these vars.
        unsafe {
            std::env::set_var("XDG_RUNTIME_DIR", &dir);
            std::env::set_var("EGR_SOCKET", dir.join("egr").join("daemon.sock"));
        }
        PrivateRuntime {
            dir,
            prev_xdg,
            prev_socket,
        }
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn socket(&self) -> PathBuf {
        self.dir.join("egr").join("daemon.sock")
    }
}

impl Drop for PrivateRuntime {
    fn drop(&mut self) {
        // Restore before the gate, so a panic in the gate cannot leave the
        // process env pointing at a directory that is about to be removed.
        match &self.prev_xdg {
            // SAFETY: the caller still holds the writer lock (declared after it).
            Some(v) => unsafe { std::env::set_var("XDG_RUNTIME_DIR", v) },
            None => unsafe { std::env::remove_var("XDG_RUNTIME_DIR") },
        }
        match &self.prev_socket {
            // SAFETY: as above.
            Some(v) => unsafe { std::env::set_var("EGR_SOCKET", v) },
            None => unsafe { std::env::remove_var("EGR_SOCKET") },
        }
        // A daemon started by the test bound under here; its node goes with the
        // tree. Nothing else may outlive a test run.
        let _ = std::fs::remove_dir_all(&self.dir);
        if !std::thread::panicking() {
            assert_real_dir_untouched("PrivateRuntime::drop");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE GATE. `resolve(None)` creates the directory it resolves to, so a
    /// unit test that calls it without a private runtime writes the developer's
    /// `$XDG_RUNTIME_DIR/egr` — measured 2026-11-26, the directory's mtime
    /// moved with no daemon yet alive, and `daemon/socket.rs` additionally
    /// REMOVED it. Under `PrivateRuntime` the same call must leave the real
    /// directory byte-for-byte alone, and the lock guards assert it on release.
    #[test]
    fn resolve_none_under_a_private_runtime_leaves_the_developer_dir_alone() {
        let _env = env();
        // Snapshot under the lock: only then is XDG guaranteed to be the
        // developer's own rather than a neighbour's private dir.
        let real = real_dir();
        let before = read_state(&real.path);
        let rt = PrivateRuntime::install("gate");
        let p = crate::daemon::socket::resolve(None).expect("resolve the default socket");
        assert!(
            p.starts_with(rt.dir()),
            "resolve(None) must land in the private runtime {}: {}",
            rt.dir().display(),
            p.display()
        );
        assert_eq!(
            p.file_name().and_then(|s| s.to_str()),
            Some("daemon.sock"),
            "the socket name is part of the contract"
        );
        assert!(p.starts_with(rt.socket().parent().unwrap()));
        assert_eq!(
            read_state(&real.path),
            before,
            "resolving under a private runtime must not touch {}",
            real.path.display()
        );
    }
}
