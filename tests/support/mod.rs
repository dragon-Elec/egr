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
//! Shared by every integration test that spawns the binary through
//! `mod support;`.
//!
//! ## Why the sandbox is not optional
//!
//! A test that lets a child inherit the developer's `XDG_RUNTIME_DIR` can
//! create a daemon on `$XDG_RUNTIME_DIR/egr/daemon.sock` — the user's real
//! socket. Measured 2026-11-26: three suite runs left daemons behind that had to
//! be found and killed by hand, one at 935 MB and 86% CPU during a build, and
//! they inherited `/tmp/opencode/egr-build.lock`, wedging the next `flock`.
//! AGENTS.md already says a lane never uses the default socket; the tests broke
//! that rule for every child they spawned without the env.
//!
//! So [`Sandbox`] is the only supported way to spawn: it puts `XDG_RUNTIME_DIR`
//! and `EGR_SOCKET` inside a per-test temp dir, reaps what the test left on
//! drop, and FAILS the test when a daemon carrying this sandbox's marker shows
//! up on the default socket. `tests/runtime_isolation.rs` adds the static gate:
//! no test file may construct the binary outside this module.

#![allow(dead_code)] // each test binary uses a different subset

use std::io::{Read as _, Write as _};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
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

/// Reap every daemon node under `root`, one level deep — both shapes the tests
/// build: `<sub>/egr/daemon.sock` (a test's `rt` and `rt2`) and an explicit
/// `--socket <sub>/<name>.sock` (the fleet fixtures). Kills first, unlinks after,
/// and never fails the test: cleanup runs during unwind too.
pub fn reap_sockets_under(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let sock = dir.join("egr").join("daemon.sock");
        if sock.exists() {
            // Constructing the guard is what kills it: Drop does the work.
            drop(DaemonGuard::attach(&sock));
        }
        // Fleet daemons are started with an explicit `--socket <dir>/name.sock`
        // and never `bind()` the `egr/daemon.sock` path. Measured 2026-11-26:
        // three such daemons outlived their test until `--idle` expired.
        let Ok(files) = std::fs::read_dir(&dir) else {
            continue;
        };
        for file in files.flatten() {
            let path = file.path();
            if path.extension().and_then(|e| e.to_str()) == Some("sock") && path.exists() {
                drop(DaemonGuard::attach(&path));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The sandbox
// ---------------------------------------------------------------------------

/// The binary under test. `CARGO_BIN_EXE_<name>` exists for integration tests
/// only, which is why every helper here lives under `tests/`.
pub fn exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_egr"))
}

fn nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// `<tmp>/egr-harness-<pid>-<nanos>`: one per test PROCESS, 0700. Sandboxes
/// live under it, so even a crashed test leaves its state in one known tree
/// instead of beside the developer's sockets.
fn tmp_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = std::env::temp_dir().join(format!("egr-harness-{}-{}", std::process::id(), nanos()));
        std::fs::create_dir_all(&dir).expect("create the harness tmp root");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .expect("chmod 0700 the harness tmp root");
        dir
    })
}

/// The socket a developer's real daemon uses (SPEC §7.0): XDG first, then the
/// `/tmp/egr-<uid>` fallback. The test process is the only place this is read —
/// every CHILD gets a sandbox dir instead.
pub fn default_socket() -> PathBuf {
    if let Some(rt) = std::env::var_os("XDG_RUNTIME_DIR") {
        if !rt.is_empty() {
            return PathBuf::from(rt).join("egr").join("daemon.sock");
        }
    }
    PathBuf::from(format!("/tmp/egr-{}/daemon.sock", uid()))
}

fn uid() -> u32 {
    use std::os::unix::fs::MetadataExt as _;
    std::fs::metadata("/proc/self").map(|m| m.uid()).unwrap_or(0)
}

/// One test's private world: `root/` is the corpus, `rt/` is `XDG_RUNTIME_DIR`.
///
/// Dropping it kills daemons bound under `dir`, removes the tree, and fails the
/// test if a daemon spawned by THIS sandbox bound the default socket instead.
/// The marker (`EGR_TEST_SANDBOX` in the child's environment) is what makes
/// that check attributable: a sibling lane's daemon does not carry it.
pub struct Sandbox {
    /// Unique per sandbox; passed to every child as `EGR_TEST_SANDBOX`.
    pub id: String,
    /// The whole world (`root/`, `rt/`); removed on drop.
    pub dir: PathBuf,
    /// Corpus / cwd for every child.
    pub root: PathBuf,
    /// `XDG_RUNTIME_DIR` for every child.
    pub rt: PathBuf,
}

impl Sandbox {
    pub fn new(tag: &str) -> Sandbox {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let id = format!("{tag}-{}-{n}", std::process::id());
        let dir = tmp_root().join(format!("{id}-{}", nanos()));
        let root = dir.join("root");
        let rt = dir.join("rt");
        std::fs::create_dir_all(&root).expect("create the sandbox root");
        std::fs::create_dir_all(&rt).expect("create the sandbox runtime dir");
        {
            use std::os::unix::fs::PermissionsExt as _;
            // 0700: the daemon warns (correctly) about a shared socket dir.
            std::fs::set_permissions(&rt, std::fs::Permissions::from_mode(0o700))
                .expect("chmod 0700 the sandbox runtime dir");
        }
        Sandbox { id, dir, root, rt }
    }

    /// The socket this sandbox's daemons use — the same path `XDG_RUNTIME_DIR`
    /// resolves to, stated explicitly so a client and a daemon cannot disagree.
    pub fn socket(&self) -> PathBuf {
        self.rt.join("egr").join("daemon.sock")
    }

    /// The real binary, isolated. Callers add args and, where a test owns a
    /// special socket or flag, override the env AFTER this (last value wins).
    pub fn cmd(&self) -> Command {
        let mut c = Command::new(exe());
        c.env("XDG_RUNTIME_DIR", &self.rt)
            .env("EGR_SOCKET", self.socket())
            .env("EGR_TEST_SANDBOX", &self.id)
            // A developer's exported value must not silently change what a
            // test exercises; a test that wants it asks through `cmd_no_daemon`.
            .env_remove("EGR_NO_DAEMON")
            // The fleet scan is process state, never the developer's daemons.
            .env_remove("EGR_TEST_FLEET_DIRS")
            .env_remove("ORT_DYLIB_PATH")
            .current_dir(&self.root);
        c
    }

    /// For tests that must never touch a daemon at all (SPEC §2.7, exit
    /// taxonomy, JSON-shape contracts).
    pub fn cmd_no_daemon(&self) -> Command {
        let mut c = self.cmd();
        c.env("EGR_NO_DAEMON", "1");
        c
    }

    /// For fleet tests: no pinned `EGR_SOCKET`.
    ///
    /// `serve --stop --all` decides its own targets and refuses a pinned socket
    /// (`--stop --all` plus `--socket` is a usage error), so a fleet sweep must
    /// run with the ambient socket removed. Isolation is unchanged:
    /// `XDG_RUNTIME_DIR` still points inside the sandbox, and the fleet daemons
    /// carry explicit `--socket` paths under the test's own fleet dir.
    pub fn cmd_fleet(&self) -> Command {
        let mut c = self.cmd();
        c.env_remove("EGR_SOCKET");
        c
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        // 1. Kill first: a killed daemon cannot remove its own node.
        reap_sockets_under(&self.dir);
        // 2. The gate. Scoped to this sandbox's marker, so a daemon another
        //    lane left on the same box is not blamed on this test.
        let stray = daemons_on_default_socket_with_marker(&self.id);
        if !stray.is_empty() {
            let msg = format!(
                "sandbox {} spawned a daemon on the DEVELOPER's socket {} (pids {stray:?}): \
                 every child must go through Sandbox::cmd",
                self.id,
                default_socket().display()
            );
            // Panicking while unwinding aborts the whole binary; say it and
            // let the original failure stand instead.
            if std::thread::panicking() {
                eprintln!("{msg}");
            } else {
                panic!("{msg}");
            }
        }
        let _ = std::fs::remove_dir_all(&self.dir);
        // Succeeds only when this was the last live sandbox in the process.
        let _ = std::fs::remove_dir(tmp_root());
    }
}

/// Pids whose argv is an egr process (the daemon is `egr-gpu` since 2026-11-26).
pub fn daemon_pids() -> Vec<u32> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .filter(|pid| is_egr(*pid))
        .collect()
}

/// Daemons currently LISTENING on `socket`, found by inode: `--socket` is not
/// always in the argv (a child that inherits `XDG_RUNTIME_DIR` has none), but
/// the bound fd always points at the node's inode.
pub fn daemons_on(socket: &Path) -> Vec<u32> {
    use std::os::unix::fs::MetadataExt as _;
    let Ok(meta) = std::fs::metadata(socket) else {
        return Vec::new();
    };
    let needle = format!("socket:[{}]", meta.ino());
    daemon_pids()
        .into_iter()
        .filter(|pid| holds_socket(*pid, &needle))
        .collect()
}

/// The user's real daemons. This is the observable the suite must never touch.
pub fn daemons_on_default_socket() -> Vec<u32> {
    daemons_on(&default_socket())
}

/// The same, restricted to daemons that inherited `marker` — i.e. ones a test
/// in this process spawned, not ones another lane left behind.
pub fn daemons_on_default_socket_with_marker(marker: &str) -> Vec<u32> {
    let needle = format!("EGR_TEST_SANDBOX={marker}");
    daemons_on_default_socket()
        .into_iter()
        .filter(|pid| environ_has(*pid, &needle))
        .collect()
}

/// Any sandbox marker on the default socket, whoever owns it. The dedicated
/// gate test uses this; `Sandbox::drop` uses the scoped form.
pub fn sandbox_markers_on_default_socket() -> Vec<(u32, String)> {
    let mut out = Vec::new();
    for pid in daemons_on_default_socket() {
        let Ok(env) = std::fs::read(format!("/proc/{pid}/environ")) else {
            continue;
        };
        for var in env.split(|c| *c == 0) {
            if let Some(v) = var.strip_prefix(b"EGR_TEST_SANDBOX=") {
                out.push((pid, String::from_utf8_lossy(v).to_string()));
            }
        }
    }
    out
}

fn holds_socket(pid: u32, needle: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
        return false;
    };
    entries.flatten().any(|e| {
        std::fs::read_link(e.path())
            .ok()
            .and_then(|t| t.to_str().map(|s| s == needle))
            .unwrap_or(false)
    })
}

fn environ_has(pid: u32, needle: &str) -> bool {
    std::fs::read(format!("/proc/{pid}/environ"))
        .map(|b| b.split(|c| *c == 0).any(|v| v == needle.as_bytes()))
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Stub-backend fixtures shared by the `serve` test modules
// ---------------------------------------------------------------------------
//
// These live here rather than in a `serve` submodule because the lifecycle,
// parity and socket modules all spawn the binary, and the structural gate
// (`runtime_isolation::only_the_support_module_names_the_binary`) wants every
// spawn to go through `Sandbox::cmd`. `egr`/`egr_with` are that spawn plus the
// one convention the serve tests share: `--embedder stub` and `EGR_EMBEDDER`.

/// The binary under test with the stub backend, in `env`'s sandbox.
pub fn egr(env: &Sandbox, args: &[&str]) -> Output {
    egr_with(env, args, &[])
}

/// Like [`egr`], plus the env overrides a fixture needs on top of the standard
/// set (last value wins; `Sandbox::cmd` has already set the sandbox socket).
pub fn egr_with(env: &Sandbox, args: &[&str], extra: &[(&str, &str)]) -> Output {
    let mut cmd = env.cmd();
    cmd.args(["--embedder", "stub"])
        .args(args)
        // A stub daemon per test: never touch the developer's real socket, and
        // a private runtime dir so `daemon.sock` cannot collide.
        .env("EGR_EMBEDDER", "stub");
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn egr")
}

pub fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

pub fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// Wait until `pred` holds, or panic after ~10 s with the given context.
pub fn wait_for(what: &str, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    panic!("timed out waiting for {what}");
}

/// A tiny index built with the stub backend, and the path its socket will use
/// (`<runtime>/egr/daemon.sock` — one fixed name, no model id).
///
/// The index is built with `--no-daemon` on purpose: otherwise the fixture
/// itself spawns a daemon (correct behaviour, but it makes every test start
/// with one already running, which is exactly what some of them assert against).
pub fn seeded_root(tag: &str) -> (Sandbox, PathBuf) {
    let env = Sandbox::new(tag);
    std::fs::write(
        env.root.join("doc.txt"),
        "the execution provider is selected here\nand the serial queue owns the model\n",
    )
    .expect("write corpus");
    let out = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(out.status.success(), "index failed: {}", stderr(&out));
    let sock = env.socket();
    (env, sock)
}

/// Read one integer field out of the flat `index --json` object. The
/// hand-rolled reader in `src/proto.rs` is a private module, and the shape here
/// is one object whose remaining values are strings/floats, so `"key":N` is
/// unambiguous for the counters these tests read.
pub fn json_usize(body: &str, key: &str) -> usize {
    let needle = format!("\"{key}\":");
    let start = body
        .find(&needle)
        .unwrap_or_else(|| panic!("key {key} missing from {body}"))
        + needle.len();
    let digits: String = body[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("key {key} is not an integer in {body}"))
}
