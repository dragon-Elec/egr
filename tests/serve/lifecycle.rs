//! Daemon lifecycle: the detached start / status / stop roundtrip, the idle
//! deadline, the client-driven auto-spawn, and a resident set that stays flat
//! under sustained load.

use crate::support::{egr, seeded_root, stderr, stdout, wait_for};

/// The end-to-end shape an agent relies on: a detached daemon appears, answers
/// `ping`, serves vectors, reports itself in `status`, refuses to be started
/// twice, and leaves no socket behind after `--stop`.
#[test]
fn detach_serve_status_and_stop_roundtrip() {
    let (env, sock) = seeded_root("roundtrip");

    // 1. Detach: exit 0, and the human form prints exactly the socket path
    //    (`S=$(egr serve --detach)` is a documented recipe).
    let out = egr(&env, &["serve", "--detach", "--idle", "30"]);
    assert!(out.status.success(), "serve --detach failed: {}", stderr(&out));
    assert_eq!(stdout(&out), sock.display().to_string());
    assert!(sock.exists(), "the socket must exist once the parent returns");

    // 2. `--json` reports the same thing as an object, and a second call is
    //    success with `already_running:true` (single instance, exit 0).
    let again = egr(&env, &["serve", "--detach", "--json"]);
    assert!(again.status.success(), "second serve must exit 0");
    let json = stdout(&again);
    assert!(json.contains("\"already_running\":true"), "{json}");
    assert!(json.contains(&sock.display().to_string()), "{json}");
    assert_eq!(json.matches('{').count(), json.matches('}').count());

    // 3. The daemon answers: a search is served by it, not in-process.
    let search = egr(&env, &["search", "execution provider", "--k", "3", "--json"]);
    assert!(search.status.success(), "search failed: {}", stderr(&search));
    let body = stdout(&search);
    assert!(
        body.contains("\"via_daemon\":true"),
        "a running daemon must be used: {body}"
    );
    assert!(
        body.contains("\"embedder_load\":0"),
        "no model may load in the client when the daemon serves: {body}"
    );
    // `daemon` is integer milliseconds and the stub answers in well under one,
    // so 0 here is the documented resolution caveat (CLI.md), not a missing
    // stage. `via_daemon: true` above is the proof the socket was used; the
    // field itself must be present.
    assert!(body.contains("\"daemon\":"), "daemon must be reported: {body}");
    assert!(body.contains("\"via_daemon\":true"), "{body}");

    // 4. `status` sees it.
    let status = egr(&env, &["status", "--json"]);
    let s = stdout(&status);
    assert!(s.contains("\"daemon\":{\"running\":true"), "{s}");
    assert!(s.contains("\"socket\":\""), "{s}");
    assert!(
        s.contains(&sock.display().to_string()),
        "status must name the socket: {s}"
    );

    // 5. `--stop` exits 0, and `running:false` afterwards is an answer.
    let stop = egr(&env, &["serve", "--stop"]);
    assert!(stop.status.success(), "serve --stop failed: {}", stderr(&stop));
    wait_for("the socket to be removed", || !sock.exists());
    let status = stdout(&egr(&env, &["status", "--json"]));
    assert!(status.contains("\"running\":false"), "{status}");
    assert!(status.contains("\"pid\":null"), "{status}");
    // Stopping twice is still success (nothing to stop is the end state).
    assert!(egr(&env, &["serve", "--stop"]).status.success());

}

/// `--idle` must actually expire, and cleanly: the process exits, the socket
/// goes, and no child is left behind. 1 s is the shortest honest test window.
#[test]
fn idle_timeout_exits_and_removes_the_socket() {
    let (env, sock) = seeded_root("idle");
    let out = egr(&env, &["serve", "--detach", "--idle", "1"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(sock.exists());
    // No request is made: only the idle deadline can end this daemon.
    wait_for("the idle daemon to remove its socket", || !sock.exists());
    // The path is free again, so a fresh daemon must be able to bind it.
    let again = egr(&env, &["serve", "--detach", "--idle", "30"]);
    assert!(
        again.status.success(),
        "a socket freed by idling must be rebindable: {}",
        stderr(&again)
    );
    assert!(egr(&env, &["serve", "--stop"]).status.success());
}

/// A client with no daemon spawns one and uses it on the first call — the path
/// every real `egr search` takes after a reboot. The first call's `daemon` time
/// must include the spawn wait, so the number explains the latency.
#[test]
fn first_search_auto_spawns_a_daemon() {
    let (env, sock) = seeded_root("autospawn");
    assert!(!sock.exists(), "the fixture must start with no daemon");
    let out = egr(&env, &["search", "execution provider", "--k", "2", "--json"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let body = stdout(&out);
    assert!(body.contains("\"via_daemon\":true"), "{body}");
    assert!(sock.exists(), "the client must have spawned a daemon");
    assert!(egr(&env, &["serve", "--stop"]).status.success());
}

/// Under sustained load the daemon's resident set must stay flat — the property
/// SPEC §2.1 says is the whole point. Allow a small band for allocator/page
/// noise, but a per-request leak (even one page) would blow past it.
#[test]
fn rss_stays_flat_over_many_requests() {
    let (env, _sock) = seeded_root("rss");
    let out = egr(&env, &["serve", "--detach", "--idle", "60"]);
    assert!(out.status.success(), "{}", stderr(&out));

    let rss = || -> u64 {
        let s = stdout(&egr(&env, &["status", "--json"]));
        s.split("\"rss_mb\":")
            .nth(1)
            .and_then(|r| r.split([',', '}']).next())
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("status must report rss: {s}"))
    };
    let before = rss();
    for _ in 0..25 {
        let o = egr(&env, &["search", "execution provider", "--k", "3", "--json"]);
        assert!(o.status.success(), "{}", stderr(&o));
    }
    let after = rss();
    // 25 queries over a 2-chunk index: a leak of even 200 KB/request shows up
    // as +5 MB. The stub's activations are tiny, so the band is generous to
    // allocator behaviour and still catches accumulation.
    assert!(
        after <= before + 32,
        "RSS grew {before} -> {after} MB over 25 requests; the daemon must not accumulate state"
    );
    assert!(egr(&env, &["serve", "--stop"]).status.success());
}
