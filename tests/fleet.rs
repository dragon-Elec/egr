//! Fleet observability, end to end (SPEC §7.0, fleet observability):
//! `status --fleet` and `serve --stop --all` against the REAL binary and
//! REAL daemons — the process behaviour (exit codes, stdout objects, which
//! daemon got stopped) is the contract, so integration is the honest level.
//! Unit covers the scan's shape (remote/tests.rs); here two stub daemons
//! are up at once, which is exactly the f2llm-plus-gemma situation the
//! feature exists for.
//!
//! Isolation: `EGR_TEST_FLEET_DIRS` points the fleet scan at one test-only
//! directory — never the developer's real `$XDG_RUNTIME_DIR/egr` or
//! `/tmp/egr-<uid>` — so `--stop --all` cannot kill a real daemon even on
//! the machine running the suite. Both daemons are stubs on explicit
//! sockets inside that dir, the fleet-observability equivalent of a
//! `--socket` daemon (the default-dir daemon case is the same code path —
//! `fleet_dirs()` is unit-tested separately for candidate coverage).

use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::{Duration, Instant};

fn exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_egr"))
}

struct Env {
    dir: PathBuf,
    fleet_dir: PathBuf,
}

fn tmp(tag: &str) -> Env {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-fleet-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let fleet_dir = dir.join("fleet");
    std::fs::create_dir_all(&fleet_dir).expect("create fleet dir");
    Env { dir, fleet_dir }
}

/// One `egr` invocation with the fleet scan pinned at this test's dir.
fn egr(env: &Env, args: &[&str]) -> Output {
    Command::new(exe())
        .args(["--embedder", "stub"])
        .args(args)
        .env("EGR_EMBEDDER", "stub")
        .env("EGR_TEST_FLEET_DIRS", &env.fleet_dir)
        .env_remove("EGR_SOCKET")
        .env_remove("XDG_RUNTIME_DIR")
        .current_dir(&env.dir)
        .output()
        .expect("spawn egr")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).trim().to_string()
}

/// Wait until `pred` holds, or panic after ~10 s with the given context
/// (AGENTS.md: anything that waits on a socket gets an explicit bound).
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

/// Start one stub daemon on `sock` and return once it answers. Two sockets
/// = two daemons: the single-instance mutex keys on the socket path, so
/// distinct paths coexist by design.
fn start_daemon(env: &Env, name: &str) -> PathBuf {
    let sock = env.fleet_dir.join(name);
    let out = egr(
        env,
        &[
            "serve",
            "--detach",
            "--socket",
            &sock.display().to_string(),
            "--idle",
            "60",
        ],
    );
    assert!(
        out.status.success(),
        "serve --detach {name} failed: {}",
        stderr(&out)
    );
    assert!(sock.exists(), "daemon {name} must be listening");
    sock
}

/// THE fleet story: two daemons up at once on distinct sockets —
/// `status --fleet` lists BOTH with the right paths/models/pids;
/// `serve --stop --all` stops BOTH; a second sweep says none running.
/// Zero daemons is exit 0 with an explicit empty answer, never an error.
#[test]
fn fleet_lists_and_stops_two_daemons_then_reports_none() {
    let env = tmp("roundtrip");
    let (sock_a, sock_b) = (start_daemon(&env, "a.sock"), start_daemon(&env, "b.sock"));

    // 1. `status --fleet --json`: one object, two entries, correct sockets.
    let out = egr(&env, &["status", "--fleet", "--json"]);
    assert!(
        out.status.success(),
        "fleet status failed: {}",
        stderr(&out)
    );
    let body = stdout(&out);
    assert!(body.starts_with("{\"fleet\":["), "{body}");
    assert_eq!(
        body.matches('{').count(),
        body.matches('}').count(),
        "stdout must be one balanced JSON object: {body}"
    );
    // One `running` per daemon, and NO daemon-level `model_id`: a daemon
    // holds a set of models, so a single id could only name one of them.
    // `residents` is the answer to "what is in there" and is empty here
    // because these stub daemons load lazily and nobody has asked them for a
    // vector yet.
    assert_eq!(
        body.matches("\"running\":true").count(),
        2,
        "both daemons: {body}"
    );
    assert!(
        !body.contains("\"model_id\":\"stub-256\""),
        "no daemon-level model_id: {body}"
    );
    assert_eq!(
        body.matches("\"residents\":[]").count(),
        2,
        "both daemons report an (empty) resident table: {body}"
    );
    assert!(body.contains(&sock_a.display().to_string()), "{body}");
    assert!(body.contains(&sock_b.display().to_string()), "{body}");
    assert!(body.contains("\"pid\":"), "{body}");
    // Human mode: one line per daemon, plus the model.
    let human = egr(&env, &["status", "--fleet"]);
    assert!(human.status.success());
    let h = stdout(&human);
    assert_eq!(h.lines().count(), 2, "one line per daemon: {h}");
    // The line names the resident count, not a single model id.
    assert!(h.contains("0 resident"), "{h}");

    // 2. `serve --stop --all`: both stopped, each outcome reported. The report
    //    is the command's OUTPUT: human mode names every daemon on stdout,
    //    one line each, plus the summary; the daemons are actually gone after.
    let sweep = egr(&env, &["serve", "--stop", "--all"]);
    assert!(
        sweep.status.success(),
        "--stop --all failed: {}",
        stderr(&sweep)
    );
    let sj = stdout(&sweep);
    assert!(sj.contains(&sock_a.display().to_string()), "{sj}");
    assert!(sj.contains(&sock_b.display().to_string()), "{sj}");
    assert!(sj.contains("stopped 2 of 2 daemon(s)"), "{sj}");
    wait_for("both sockets to go away", || {
        !sock_a.exists() && !sock_b.exists()
    });

    // 3. Second sweep: nothing to stop is success with an explicit message
    //    (human), and an empty fleet (JSON) — absence is an answer.
    let again_h = egr(&env, &["serve", "--stop", "--all"]);
    assert!(again_h.status.success());
    assert!(
        stdout(&again_h).contains("no daemons running"),
        "{}",
        stdout(&again_h)
    );
    let again_j = egr(&env, &["status", "--fleet", "--json"]);
    assert!(again_j.status.success());
    assert_eq!(stdout(&again_j), "{\"fleet\":[]}");
    let none_h = egr(&env, &["status", "--fleet"]);
    assert!(none_h.status.success());
    assert_eq!(stdout(&none_h), "no daemons running");

    let _ = std::fs::remove_dir_all(&env.dir);
}

/// A refused node in the fleet dir (a crash corpse, or a daemon between
/// bind and listen — the stale.rs age gate exists for this state) is
/// REPORTED as not answering and is NEVER touched: fleet listing is a read
/// (SPEC §2.7 in spirit — `status` never destroys state), and only
/// `serve --stop`/`bind` own removal decisions.
#[test]
fn fleet_reports_a_refused_node_without_touching_it() {
    let env = tmp("refused");
    let sock = start_daemon(&env, "live.sock");
    // A young refused node: bind then drop. It is younger than the 2 s
    // start grace by construction, so a DECIDER (bind/stop) must leave it
    // alone; a LISTER must too, and must say so.
    let l = std::os::unix::net::UnixListener::bind(env.fleet_dir.join("corpse.sock")).unwrap();
    drop(l);

    let out = egr(&env, &["status", "--fleet", "--json"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let body = stdout(&out);
    assert!(
        body.contains("\"running\":true"),
        "the live daemon must be listed: {body}"
    );
    // The refused node is a `null` entry: visible on the machine path, not
    // silently dropped (a fleet list that under-reports is the bug this
    // feature exists to fix), and not a `running:false` object (nothing
    // answered there — claiming stats-level knowledge would be a lie).
    assert!(
        body.contains(",null"),
        "the refused node must appear: {body}"
    );

    let human = egr(&env, &["status", "--fleet"]);
    assert!(human.status.success());
    assert!(
        stdout(&human).contains("corpse.sock not answering"),
        "the note must name the node: {}",
        stdout(&human)
    );

    // --stop --all skips it; the sweep still stops the live one. Both facts
    // must be visible in the sweep's own output (stdout): the skip line names
    // the node, the summary says 1 of 2.
    let sweep = egr(&env, &["serve", "--stop", "--all"]);
    assert!(sweep.status.success(), "{}", stderr(&sweep));
    let body = stdout(&sweep);
    assert!(
        body.contains(&format!("stopped {}", sock.display())),
        "{body}"
    );
    assert!(
        body.contains("skipped") && body.contains("corpse.sock"),
        "the skip must name the node: {body}"
    );
    assert!(body.contains("stopped 1 of 2 daemon(s)"), "{body}");
    wait_for("the live socket to go", || !sock.exists());
    // The corpse was not unlinked by a lister or a sweep.
    assert!(
        env.fleet_dir.join("corpse.sock").exists(),
        "status/stop --all must never remove a node"
    );

    let _ = std::fs::remove_dir_all(&env.dir);
}

/// The exactly-one-of rule, matching `drop <path> | --all`: `--stop --all`
/// with `--socket` is a usage error (exit 2 in --json mode, one envelope on
/// stdout), because "sweep everything" and "stop THIS one" are different
/// intents and guessing between them is the failure the rule prevents.
#[test]
fn stop_all_with_socket_is_a_usage_error() {
    let env = tmp("conflict");
    let out = egr(
        &env,
        &[
            "serve",
            "--stop",
            "--all",
            "--socket",
            "/x/y.sock",
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(2), "usage class, not failure");
    let body = stdout(&out);
    assert!(body.contains("\"error\":{\"message\":"), "{body}");
    assert!(body.contains("\"hint\":"), "{body}");
    assert!(
        body.contains("cannot be used with"),
        "clap's conflict message is the error: {body}"
    );
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// `serve --stop --all` with an empty fleet dir: exit 0, explicit "no
/// daemons running" — same rule as the single-daemon `--stop`, where
/// "nothing to stop" is the desired end state, not an error.
#[test]
fn stop_all_with_empty_dir_is_success() {
    let env = tmp("empty");
    let out = egr(&env, &["serve", "--stop", "--all"]);
    assert!(out.status.success());
    assert!(
        stdout(&out).contains("serve: no daemons running"),
        "the human message must be explicit: {}",
        stdout(&out)
    );
    let jout = egr(&env, &["serve", "--stop", "--all", "--json"]);
    assert!(jout.status.success());
    assert_eq!(stdout(&jout), "{\"stopped\":0,\"failed\":0,\"fleet\":[]}");
    let _ = std::fs::remove_dir_all(&env.dir);
}
