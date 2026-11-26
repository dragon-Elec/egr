//! The gate: no test may put a daemon on the developer's socket.
//!
//! Why this file exists (measured 2026-11-26): three suite runs left daemons on
//! `$XDG_RUNTIME_DIR/egr/daemon.sock` — one at 935 MB burning 86% CPU during a
//! build — and each had to be found and killed by hand. Some also inherited the
//! `/tmp/opencode/egr-build.lock` fd, so the next `flock` waited on a test
//! process that had already exited. `tests/support::Sandbox` is the fix; these
//! tests are what keep a new test from undoing it.
//!
//! Two gates, and they fail for different mistakes:
//!
//! 1. runtime — a command that really does auto-spawn a daemon lands on the
//!    sandbox socket, and no process carrying this sandbox's marker is bound to
//!    the developer's. (`Sandbox::drop` repeats the marker check for every test
//!    in every binary, so this is belt and braces rather than the only one.)
//! 2. structural — only `support/mod.rs` may name the binary. A test that
//!    builds its own `Command` instead of `Sandbox::cmd` would inherit the
//!    real `XDG_RUNTIME_DIR` and reintroduce the leak.

mod support;

use support::Sandbox;

fn stdout(o: &std::process::Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

/// The isolation itself: a private runtime dir, distinct from the developer's,
/// and children are told to use it explicitly.
#[test]
fn the_sandbox_runtime_dir_is_private_and_not_the_developer_one() {
    let a = Sandbox::new("iso-a");
    let b = Sandbox::new("iso-b");
    assert_ne!(a.rt, b.rt, "two sandboxes must not share a runtime dir");
    assert_ne!(
        a.socket(),
        support::default_socket(),
        "a sandbox socket must never resolve to the developer's: {}",
        support::default_socket().display()
    );
    assert!(
        a.rt.starts_with(std::env::temp_dir()),
        "the runtime dir must live under tmp, got {}",
        a.rt.display()
    );
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&a.rt).expect("stat rt").permissions().mode();
        assert_eq!(
            mode & 0o777,
            0o700,
            "a socket dir shared with group/others is the hazard the daemon warns about"
        );
    }
    let out = a
        .cmd()
        .args(["--embedder", "stub", "status", "--json"])
        .env("EGR_EMBEDDER", "stub")
        .output()
        .expect("spawn status");
    let body = stdout(&out);
    if body.contains("\"socket\":") {
        assert!(
            body.contains(&a.socket().display().to_string()),
            "the child must resolve the sandbox socket, got: {body}"
        );
    }
}

/// The behaviour that caused the leak: a search with no daemon running
/// auto-spawns one. It must land in the sandbox, and nothing with this
/// sandbox's marker may appear on the developer's socket.
#[test]
fn an_auto_spawned_daemon_lands_in_the_sandbox() {
    let sb = Sandbox::new("iso-spawn");
    std::fs::write(
        sb.root.join("doc.txt"),
        "the execution provider is selected here\nand the serial queue owns the model\n",
    )
    .expect("write corpus");
    let index = sb
        .cmd_no_daemon()
        .args(["--embedder", "stub", "--no-daemon", "index", ".", "--json"])
        .output()
        .expect("spawn index");
    assert!(
        index.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&index.stderr)
    );
    assert!(!sb.socket().exists(), "the fixture starts with no daemon");

    let out = sb
        .cmd()
        .args(["--embedder", "stub", "search", "execution provider", "--json"])
        .env("EGR_EMBEDDER", "stub")
        .output()
        .expect("spawn search");
    assert!(
        out.status.success(),
        "search failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = stdout(&out);
    assert!(
        body.contains("\"via_daemon\":true"),
        "the search must be served by a daemon: {body}"
    );
    assert!(
        sb.socket().exists(),
        "the daemon must bind the sandbox socket {}",
        sb.socket().display()
    );
    // Scoped to this sandbox's marker, so a daemon another lane left on the box
    // cannot fail this test.
    let stray = support::daemons_on_default_socket_with_marker(&sb.id);
    assert!(
        stray.is_empty(),
        "this sandbox spawned a daemon on the developer's socket {} (pids {stray:?})",
        support::default_socket().display()
    );
}

/// The structural gate. The binary-path env var is how a test gets the binary;
/// if only `support/mod.rs` names it, every spawn goes through `Sandbox::cmd`
/// and the private runtime dir is not optional.
#[test]
fn only_the_support_module_names_the_binary() {
    // Split so this file does not contain the needle it searches for.
    let needle = ["CARGO_BIN_EXE", "_egr"].concat();
    let tests = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut offenders = Vec::new();
    let entries = std::fs::read_dir(&tests).expect("read tests/");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("read a test file");
        if src.contains(&needle) {
            offenders.push(
                path.file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| path.display().to_string()),
            );
        }
    }
    assert!(
        offenders.is_empty(),
        "{needle} appears in {offenders:?}; spawn only through support::Sandbox, \
         which sets XDG_RUNTIME_DIR and EGR_SOCKET inside a temp dir"
    );
    let support_src =
        std::fs::read_to_string(tests.join("support").join("mod.rs")).expect("read support");
    assert!(
        support_src.contains(&needle),
        "support/mod.rs must stay the one place that names the binary"
    );
}
