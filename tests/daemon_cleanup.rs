//! Daemon cleanup and fleet truth (DISPATCH-GPU-PIPELINE §1/§2).
//!
//! Three properties, all about *processes* rather than functions, so they run
//! against the real binary:
//!
//! 1. A fixture that owns a daemon kills its pid, and the pid is gone after —
//!    the guarantee `let _ = serve --stop` never gave.
//! 2. The same guard fires during unwind, i.e. a failing test cannot leak a
//!    daemon holding ~295 MB RSS and ~880 MB of VRAM. **The panic printed by
//!    this test is expected** and the test passes.
//! 3. `status --fleet` finds a daemon living in a private `XDG_RUNTIME_DIR`
//!    (which is how the suite and `serve --detach` under a custom runtime dir
//!    bind one) and its `vram_mb` matches an independent `/proc` read.
//!
//! The VRAM agreement is asserted on a `stub` daemon, which opens no GPU: the
//! figure is 0 and both readings must still agree. A NON-ZERO figure needs the
//! real judge, whose weights are gitignored, so an automated version would skip
//! on any clone without `models/` — that measurement lives in
//! `docs/REPORT-GPU-PIPELINE.md` instead of here.

mod support;

use std::path::{Path, PathBuf};
use std::process::{Child, Output};
use std::time::{Duration, Instant};

use support::DaemonGuard;

/// One test's world: an indexed corpus, plus a private runtime dir so its
/// `daemon.sock` cannot collide with the developer's live daemon. The sandbox
/// is also the cleanup and the "no daemon on the default socket" gate.
type World = support::Sandbox;

fn world(tag: &str) -> World {
    let w = World::new(tag);
    std::fs::write(
        w.root.join("doc.txt"),
        "the execution provider is selected here\nand the serial queue owns the model\n",
    )
    .expect("write corpus");
    // `--no-daemon`: the fixture must not start one, or every test would begin
    // with a daemon to clean up before it has asserted anything.
    let out = w
        .cmd_no_daemon()
        .args(["--embedder", "stub", "--no-daemon", "index", ".", "--json"])
        .output()
        .expect("spawn index");
    assert!(
        out.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    w
}

fn wait_for(what: &str, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    panic!("timed out waiting for {what}");
}

fn proc_exists(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// Spawn a daemon in the FOREGROUND, so the fixture holds a real `Child` and
/// the test can prove the pid it kills is the pid that was running.
fn serve_foreground(w: &World) -> (Child, PathBuf) {
    let child = w
        .cmd()
        .args(["--embedder", "stub", "serve", "--idle", "120"])
        .spawn()
        .expect("spawn serve");
    let sock = w.rt.join("egr").join("daemon.sock");
    wait_for("the daemon to bind", || sock.exists());
    (child, sock)
}

#[test]
fn a_killed_child_leaves_no_process_and_no_socket() {
    let w = world("killchild");
    let (child, sock) = serve_foreground(&w);
    let pid = child.id();
    assert!(proc_exists(pid), "the daemon must be running first");

    // The guard is the cleanup: SIGKILL + wait + unlink.
    drop(DaemonGuard::own(child, &sock));

    assert!(
        !proc_exists(pid),
        "pid {pid} survived the guard — an orphan daemon is invisible to `status --fleet` \
         outside the default dirs and holds VRAM (DISPATCH-GPU-PIPELINE §1)"
    );
    assert!(
        !sock.exists(),
        "the guard must unlink the node its daemon could not remove itself: {}",
        sock.display()
    );
    let _ = std::fs::remove_dir_all(&w.dir);
}

/// The cleanup that matters most: a test that FAILS must not leak the daemon.
/// `catch_unwind` stands in for the harness's unwind, and the panic is
/// deliberately printed — it is the condition under test.
#[test]
fn the_guard_fires_when_the_test_panics() {
    let w = world("panic");
    let (child, sock) = serve_foreground(&w);
    let pid = child.id();

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe({
        let sock = sock.clone();
        move || {
            let _guard = DaemonGuard::own(child, sock);
            panic!("EXPECTED panic: simulates a failing test with a live daemon");
        }
    }));

    assert!(outcome.is_err(), "the closure must have panicked");
    assert!(
        !proc_exists(pid),
        "unwind must still kill pid {pid}: an orphaned burn daemon holds ~880 MB of VRAM"
    );
    assert!(!sock.exists(), "unwind must still unlink {}", sock.display());
    let _ = std::fs::remove_dir_all(&w.dir);
}

/// A detached daemon under a private runtime dir must be findable — that is the
/// exact shape that used to be invisible — and the VRAM it reports must equal
/// an independent `/proc` read (same source, so exact, not approximate).
#[test]
fn the_fleet_finds_a_private_runtime_dir_daemon_and_agrees_with_proc() {
    let w = world("fleet");
    let out = w
        .cmd()
        .args(["--embedder", "stub", "serve", "--detach", "--idle", "120"])
        .output()
        .expect("spawn serve --detach");
    assert!(
        out.status.success(),
        "serve --detach failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let sock = w.rt.join("egr").join("daemon.sock");
    wait_for("the detached daemon to bind", || sock.exists());
    let guard = DaemonGuard::attach(&sock);

    // No EGR_TEST_FLEET_DIRS: the REAL scan must find it, through
    // `$XDG_RUNTIME_DIR/egr`, which is why the temp roots are scanned at all.
    let fleet = w
        .cmd()
        .args(["status", "--fleet", "--json"])
        .output()
        .expect("spawn status --fleet");
    assert!(
        fleet.status.success(),
        "status --fleet failed: {}",
        String::from_utf8_lossy(&fleet.stderr)
    );
    let body = String::from_utf8_lossy(&fleet.stdout).to_string();
    assert!(
        body.contains(&sock.display().to_string()),
        "the fleet must list a daemon on a private runtime dir: {body}"
    );

    let pid = field_u64(&body, "pid").expect("the entry must carry a pid") as u32;
    let vram = field_opt_u64(&body, "vram_mb").expect("vram_mb must be a number or null");
    let vram = vram.expect("a readable /proc must give a number, not null");
    assert_eq!(
        vram,
        proc_vram_mb(pid),
        "the reported vram_mb must equal the /proc read for pid {pid}: {body}"
    );
    assert!(
        field_u64(&body, "vram_peak_mb").is_some(),
        "vram_peak_mb must be present (null until sampled, a number after stats): {body}"
    );

    drop(guard);
    assert!(!proc_exists(pid), "the detached daemon must be killed by its pid");
}

/// The same read `src/vram.rs` does, written independently on purpose: a test
/// that imported the implementation would prove only that it agrees with
/// itself. Per file `drm-total-vram` wins over `drm-memory-vram` (one
/// accounting, and summing both reads double on amdgpu), and files for the SAME
/// `drm-pdev` fold with max — two render fds report one card's total twice.
fn proc_vram_mb(pid: u32) -> u64 {
    let dir = format!("/proc/{pid}/fdinfo");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return 0;
    };
    let mut per_dev: Vec<(String, u64)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let mut legacy = None;
        let mut dev = String::new();
        for line in text.lines() {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let value = value.trim();
            if key.trim() == "drm-pdev" {
                dev = value.to_string();
                continue;
            }
            let value = value.strip_suffix("KiB").unwrap_or(value).trim();
            let Ok(k) = value.parse::<u64>() else {
                continue;
            };
            match key.trim() {
                "drm-total-vram" => {
                    legacy = Some(k);
                    break;
                }
                "drm-memory-vram" => legacy = Some(k),
                _ => {}
            }
        }
        let Some(k) = legacy else { continue };
        match per_dev.iter_mut().find(|(d, _)| *d == dev) {
            Some((_, have)) => *have = (*have).max(k),
            None => per_dev.push((dev, k)),
        }
    }
    per_dev.iter().map(|(_, k)| *k).sum::<u64>() / 1024
}

/// First occurrence of `"key":` followed by a number.
fn field_u64(body: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let start = body.find(&needle)? + needle.len();
    let digits: String = body[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// `Some(Some(n))` = a number, `Some(None)` = an explicit `null`, `None` = the
/// key is absent. The three cases must stay distinguishable: a null that reads
/// as 0 is the failure this whole change exists to prevent.
fn field_opt_u64(body: &str, key: &str) -> Option<Option<u64>> {
    let needle = format!("\"{key}\":");
    let start = body.find(&needle)? + needle.len();
    if body[start..].starts_with("null") {
        return Some(None);
    }
    Some(Some(field_u64(body, key)?))
}

/// A stub daemon opens no GPU, so `vram_mb` is 0 — but a build with the GPU
/// arm still reports the number rather than omitting it. Guards against a
/// regression that only emits the field on a GPU box.
#[test]
fn a_daemon_that_holds_no_gpu_reports_zero_not_null() {
    let w = world("zero");
    let out: Output = w
        .cmd()
        .args(["--embedder", "stub", "serve", "--detach", "--idle", "120"])
        .output()
        .expect("spawn serve --detach");
    assert!(out.status.success());
    let sock = w.rt.join("egr").join("daemon.sock");
    wait_for("the detached daemon to bind", || sock.exists());
    let guard = DaemonGuard::attach(&sock);

    let fleet = w
        .cmd()
        .args(["status", "--fleet", "--json"])
        .output()
        .expect("spawn status --fleet");
    let body = String::from_utf8_lossy(&fleet.stdout).to_string();
    assert_eq!(
        field_opt_u64(&body, "vram_mb"),
        Some(Some(0)),
        "a readable /proc with no GPU fd is 0 MB, which is an answer: {body}"
    );
    drop(guard);
}

/// The fleet fixtures start daemons on explicit `<dir>/fleet/*.sock` paths, not
/// the `<rt>/egr/daemon.sock` shape. Dropping a sandbox while one is live must
/// reap it too — measured 2026-11-26: three such daemons outlived their test
/// until `--idle` expired, the exact orphan this module exists for.
#[test]
fn a_sandbox_reaps_a_daemon_on_an_explicit_fleet_socket() {
    let w = world("reap-fleet");
    let fleet = w.dir.join("fleet");
    std::fs::create_dir_all(&fleet).expect("create fleet dir");
    let sock = fleet.join("a.sock");
    let out = w
        .cmd_fleet()
        .args([
            "--embedder",
            "stub",
            "serve",
            "--detach",
            "--idle",
            "30",
            "--socket",
        ])
        .arg(&sock)
        .output()
        .expect("spawn serve --detach");
    assert!(
        out.status.success(),
        "serve --detach failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    wait_for("the fleet daemon to bind", || sock.exists());

    let status = w
        .cmd()
        .args(["status", "--json"])
        .env("EGR_SOCKET", &sock)
        .output()
        .expect("spawn status");
    let body = String::from_utf8_lossy(&status.stdout).to_string();
    let pid = field_u64(&body, "pid").expect("status must report the pid") as u32;
    assert!(proc_exists(pid), "the daemon must be running first");

    // Dropping the sandbox is the cleanup; no `serve --stop` is involved.
    drop(w);
    assert!(
        !proc_exists(pid),
        "pid {pid} survived the sandbox: an explicit fleet socket must be reaped too"
    );
    assert!(!sock.exists(), "the node must be unlinked: {}", sock.display());
}
