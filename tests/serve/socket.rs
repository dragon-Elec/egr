//! The socket and stale-node gate: a SIGKILLed daemon leaves its node behind,
//! and the next `serve` must recognise it as stale and rebind, while a *live*
//! socket must never be unlinked. This is the crash-recovery contract.

use std::path::Path;
use std::process::{Child, Command};

use crate::support::{egr, egr_with, seeded_root, stderr, stdout, wait_for};

/// Kill the daemon with SIGKILL so the socket file is left behind: the next
/// `serve` must recognise it as stale (no listener) and rebind, while a *live*
/// socket must never be unlinked.
#[test]
fn a_stale_socket_is_reclaimed_but_a_live_one_is_not() {
    let (env, sock) = seeded_root("stale");
    let out = egr(&env, &["serve", "--detach", "--idle", "30"]);
    assert!(out.status.success(), "{}", stderr(&out));

    // Find the daemon's pid via `status`, then SIGKILL it: no cleanup runs.
    let status = stdout(&egr(&env, &["status", "--json"]));
    let pid = status
        .split("\"pid\":")
        .nth(1)
        .and_then(|r| r.split([',', '}']).next())
        .and_then(|p| p.parse::<u32>().ok())
        .unwrap_or_else(|| panic!("status must report the pid: {status}"));
    let _: Child = {
        let mut c = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .spawn()
            .expect("kill -9");
        c.wait().expect("wait for kill");
        c
    };
    wait_for("the killed daemon to stop", || {
        !Path::new(&format!("/proc/{pid}")).exists()
    });
    assert!(sock.exists(), "SIGKILL must leave the socket node behind");

    // A live socket first: the new daemon must report "already running" and
    // leave the file alone. (Rebinding is the stale case, tested next.)
    // The corpse is <2 s old - younger than the production start grace - so
    // the age gate (tests/socket_race.rs) correctly protects it as a possible
    // starter; the fixture pins the grace off so this test stays about the
    // RECLAIM, which is what it existed for.
    let revived = egr_with(
        &env,
        &["serve", "--detach", "--idle", "30"],
        &[("EGR_TEST_START_GRACE_MS", "0")],
    );
    assert!(
        revived.status.success(),
        "a stale socket must not prevent a daemon from starting: {}",
        stderr(&revived)
    );
    // And it serves.
    let body = stdout(&egr(&env, &["search", "execution provider", "--k", "2", "--json"]));
    assert!(body.contains("\"via_daemon\":true"), "{body}");

    // Now the live case: a second `serve` must exit 0 and not disturb it.
    let second = egr(&env, &["serve", "--detach", "--json"]);
    assert!(second.status.success());
    assert!(stdout(&second).contains("\"already_running\":true"));
    let after = stdout(&egr(&env, &["status", "--json"]));
    assert!(after.contains("\"running\":true"), "{after}");

    assert!(egr(&env, &["serve", "--stop"]).status.success());
}
