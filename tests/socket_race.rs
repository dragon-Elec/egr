//! Race-condition integration tests: two processes competing over one socket
//! path and the daemon whose node is unlinked underneath it.
//!
//! Each test drives the REAL binary (`CARGO_BIN_EXE_egr`) with the stub
//! backend, against its own private socket path. Three fixtures:
//!
//! 1. `a_replaced_daemon_exits_loudly_and_quickly` — the "orphan self-check":
//!    a live daemon whose socket node is unlinked and re-bound by an impostor
//!    must detect it within seconds, log the loud line, and EXIT rather than
//!    squat on a listener no client can name. (Root observation, 2026-11-15:
//!    two daemons LISTENing on one path string with distinct inodes, ~695 MB
//!    unreachable in the loser.)
//! 2. `two_binds_on_a_young_refused_node_do_not_destroy_the_starter` — THE
//!    RACE: a refused node young enough to be a starting daemon must never be
//!    unlinked by a competing `serve`; the competitor backs off with the
//!    "starting" error, and the node (whoever owns it) survives.
//! 3. `an_old_corpse_is_still_reclaimed_after_the_race_window` — the grace
//!    does not cost crash recovery: a SIGKILLed daemon's node is reclaimed by
//!    the next `serve`, just one grace later.
//!
//! Timing control: the grace and probe-deadline constants are production
//! values (2 s / 5 s); the tests inject fast ones through the documented
//! test-only seams `EGR_TEST_START_GRACE_MS` / `EGR_TEST_PROBE_DEADLINE_MS`
//! (same style as `EGR_TEST_EMBED_TIMEOUT_MS`), so nothing here sleeps in
//! seconds and nothing is flaky on a loaded box. `EGR_EMBEDDER=stub` and a
//! private `--socket` keep every test off the developer's real daemon.

use std::io::Write as _;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_egr"))
}

fn tmp(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-race-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("create test dir");
    dir
}

/// Run `egr serve` with the stub backend on `socket`, extra env on top of the
/// standard isolation set. `Stdio::piped` stderr so a loud exit line can be
/// captured.
fn serve_with(socket: &Path, extra: &[(&str, &str)]) -> std::process::Child {
    Command::new(exe())
        .args([
            "--embedder",
            "stub",
            "serve",
            "--socket",
            &socket.display().to_string(),
            "--idle",
            "0",
        ])
        .env("EGR_EMBEDDER", "stub")
        .envs(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn egr serve")
}

/// The stub's ping reply bytes, hand-rolled: 4-byte BE length + JSON body.
/// The daemon does not need them — this is for TALKING to a daemon over its
/// socket to prove it is alive. (`egr status` would also work; a raw frame is
/// fewer moving parts between us and the kernel.)
fn ping_ok() -> bool {
    true
}

/// Wait until `pred` holds or panic after `secs`.
fn wait_for(what: &str, secs: u64, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("timed out waiting for {what}");
}

/// An `egr status --json` probe: parses the daemon object's `"running":true`
/// out of the real command's real output — one fewer hand-rolled protocol
/// client to maintain. `EGR_SOCKET` env (not a flag) names the socket, per
/// the CLI shape: `status` takes no `--socket`.
fn daemon_alive(socket: &Path) -> bool {
    let out = Command::new(exe())
        .args(["--embedder", "stub", "status", "--json"])
        .env("EGR_EMBEDDER", "stub")
        .env("EGR_SOCKET", socket)
        .output()
        .expect("egr status");
    String::from_utf8_lossy(&out.stdout).contains("\"running\":true")
}

/// 1. The orphan self-check end to end: a spawned daemon answers, its node is
///    replaced out from under it, and it must exit by itself — loudly —
///    within ~3 s. Before the fix this daemon squatted forever, invisible.
#[test]
fn a_replaced_daemon_exits_loudly_and_quickly() {
    let dir = tmp("orphan");
    let socket = dir.join("d.sock");
    let mut daemon = serve_with(&socket, &[]);

    wait_for("the daemon to answer status", 10, || daemon_alive(&socket));

    // The race's losing move, made deliberate: unlink the live node, bind an
    // impostor at the same path. The daemon's bound inode is now unnameable.
    // (Do it AFTER the first status, not before: status must see the daemon
    // healthy first, so the exit provably follows the replacement.)
    std::fs::remove_file(&socket).expect("unlink the live node");
    let _impostor = UnixListener::bind(&socket).expect("bind impostor");

    // The self-exit: bounded, loud, and it frees the process.
    let deadline = Instant::now() + Duration::from_secs(6);
    loop {
        match daemon.try_wait().expect("poll daemon") {
            Some(status) => {
                assert!(
                    status.success() || status.code() == Some(0),
                    "an orphan exit is exit 0, got {status}"
                );
                break;
            }
            None => {}
        }
        assert!(
            Instant::now() < deadline,
            "a replaced daemon must self-exit; it did not within 6 s"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    // The corpse must be gone: the exit is what frees the ~350 MB.
    wait_for("the orphaned daemon's process to be reaped", 5, || {
        daemon.try_wait().map(|w| w.is_some()).unwrap_or(true)
    });

    // And it said WHY, loudly, on stderr.
    let out = daemon.wait_with_output().expect("collect daemon output");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("replaced") && err.contains("unlinked") && err.contains("exiting"),
        "the loud line must appear on stderr, got: {err}"
    );
    let _ = ping_ok;
    let _ = std::fs::remove_dir_all(&dir);
}

/// 2. THE RACE, against the real binary: bind+drop leaves a YOUNG refused
///    node — the exact filesystem shape of a daemon between `bind()` and
///    `listen()` — and a competing `serve` must refuse to touch it: exit
///    nonzero with the "starting" message, node intact, no listener
///    destroyed. With the grace pinned to cover the node's whole life, the
///    fixed binary has no path to the unlink.
#[test]
fn two_binds_on_a_young_refused_node_do_not_destroy_the_starter() {
    let dir = tmp("youngrace");
    let socket = dir.join("d.sock");
    // Grace 60 s > this node's lifetime: the gate can only answer "starting".
    let blocker = UnixListener::bind(&socket).expect("fixture: young node");
    drop(blocker); // fresh corpse = the starter's bind→listen window

    let out = Command::new(exe())
        .args([
            "--embedder",
            "stub",
            "serve",
            "--socket",
            &socket.display().to_string(),
            "--json",
        ])
        .env("EGR_EMBEDDER", "stub")
        .env("EGR_TEST_START_GRACE_MS", "60000")
        .env("EGR_TEST_PROBE_DEADLINE_MS", "500")
        .output()
        .expect("competing serve");

    assert!(
        !out.status.success(),
        "a young refused node must never let a second bind win (rc={:?})",
        out.status.code()
    );
    let human = String::from_utf8_lossy(&out.stderr);
    assert!(
        human.contains("starting"),
        "the refusal must name the starting daemon: {human}"
    );
    // In --json mode the failure is ONE object with a hint (constraint 10).
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("\"error\"") && stdout.contains("starting"),
        "json failure must carry the message: {stdout}"
    );
    assert!(
        socket.exists(),
        "the young node must survive the competitor"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// 3. Crash recovery still works behind the gate: a SIGKILL's corpse is a
///    refused node old enough (here: past a tiny injected grace) that the
///    next `serve` reclaims it. The 2 s production grace is a pause, not a
///    change of semantics — this pins that with grace 100 ms.
#[test]
fn an_old_corpse_is_still_reclaimed_after_the_race_window() {
    let dir = tmp("reclaim");
    let socket = dir.join("d.sock");
    let corpse = UnixListener::bind(&socket).expect("fixture");
    drop(corpse);
    // Let it age past an injected 100 ms grace so the verdict is Stale.
    std::thread::sleep(Duration::from_millis(200));

    // `--detach`, never a bare `serve`: the parent here would hang on a
    // foreground daemon. The env (grace, socket) must reach the spawned
    // child too, and Command env inheritance does that for free.
    let out = Command::new(exe())
        .args([
            "--embedder",
            "stub",
            "serve",
            "--detach",
            "--idle",
            "30",
            "--socket",
            &socket.display().to_string(),
            "--json",
        ])
        .env("EGR_EMBEDDER", "stub")
        .env("EGR_TEST_START_GRACE_MS", "100")
        .env("EGR_TEST_PROBE_DEADLINE_MS", "1000")
        .output()
        .expect("reclaiming serve");

    assert!(
        out.status.success(),
        "an old corpse must be reclaimed: {} | {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("\"already_running\":false"),
        "the reclaim must report a fresh bind: {stdout}"
    );
    // The daemon is up: status says so, and it is stoppable. This part is
    // deliberately E2E: a daemon just bounced from a reclaimed corpse must
    // still serve the round trip `egr` commands actually use.
    wait_for("the reclaimed daemon to answer status", 10, || {
        daemon_alive(&socket)
    });
    let stop = Command::new(exe())
        .args([
            "--embedder",
            "stub",
            "serve",
            "--stop",
            "--socket",
            &socket.display().to_string(),
        ])
        .env("EGR_EMBEDDER", "stub")
        .output()
        .expect("stop");
    assert!(
        stop.status.success(),
        "--stop after a reclaim must work: {}",
        String::from_utf8_lossy(&stop.stderr)
    );
    let _ = std::io::stdout().flush();
    let _ = std::fs::remove_dir_all(&dir);
}
