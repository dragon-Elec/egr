//! Tests for the daemon client, kept in one module so the `src/remote/` split
//! changed nothing that is asserted. They still drive the REAL listen loop over
//! a real unix socket; only the module path moved.
//!
//! Imports are explicit rather than `use super::*` for everything: `super` is
//! now `remote`, and a glob there would hide which half of the module a test
//! depends on.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use crate::ceremony::{Ceremony, Kind};
use crate::daemon::server::{self, Bound};
use crate::embedder::{Embedder, STUB_DIM, StubEmbedder};
use crate::proto::{self, Request};

use super::embed::{RemoteEmbedder, embed_timeout};
use super::lifecycle::{DaemonInfo, StopAllOutcome, short};
use super::*;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("egr-test-remote-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// End-to-end over a real unix socket: a stub daemon on a temp path, a
/// client that asks it for vectors. Results must equal the in-process
/// stub's, exactly — same ceremony, same values, no rounding drift.
#[test]
fn remote_embed_matches_in_process_stub() {
    let _env = crate::testlock::env();
    let dir = tmp("stub");
    let socket = dir.join("d.sock");
    let Bound::Listening(listener) = server::bind(&socket).unwrap() else {
        panic!("temp socket must bind");
    };
    // Serve in a thread using the real listen loop, with an idle timeout so
    // the thread cannot outlive the test.
    let cfg = server::Config {
        socket: socket.clone(),
        model_id: format!("stub-{STUB_DIM}"),
        dim: STUB_DIM,
        idle: Duration::from_secs(5),
    };
    let handle = std::thread::spawn(move || {
        server::serve(
            listener,
            cfg,
            crate::daemon::residents::Residents::with_stub_embedder(Box::new(StubEmbedder::new(
                STUB_DIM,
            ))),
        )
    });

    let mut client =
        RemoteEmbedder::connect(
            &socket,
            &format!("stub-{STUB_DIM}"),
            STUB_DIM,
            crate::infer::RuntimeKind::Ort,
        )
        .unwrap();
    assert_eq!(client.dim(), STUB_DIM);
    assert_eq!(client.model_id(), format!("stub-{STUB_DIM}"));
    let texts: Vec<String> = vec!["alpha".into(), "beta gamma".into(), "héllo→漢字".into()];
    let got = client.embed_batch(&texts).unwrap();
    let mut local = StubEmbedder::new(STUB_DIM);
    let want = local.embed_batch(&texts).unwrap();
    assert_eq!(got, want, "the daemon's vectors must be bit-identical");
    // The ceremony the daemon never sees must match the local backend's.
    assert_eq!(
        client.chunk_input("/x/a.rs", "body"),
        local.chunk_input("/x/a.rs", "body")
    );
    assert_eq!(client.query_input("q"), local.query_input("q"));
    assert_eq!(client.texts_sent(), 3);
    assert!(client.socket_ms() <= 5_000);

    // A model this daemon cannot serve is still refused, by name: attaching is
    // for models the daemon advertises, not for any id at all.
    let err = match RemoteEmbedder::connect(
        &socket,
        "stub-999",
        999,
        crate::infer::RuntimeKind::Ort,
    ) {
        Ok(_) => panic!("a model the daemon does not serve must be refused"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(msg.contains("cannot serve model 'stub-999'"), "{msg}");
    assert!(
        msg.contains(&format!("stub-{STUB_DIM}")),
        "the refusal must name what the daemon DOES hold: {msg}"
    );

    // Shut the daemon down over the wire and confirm the socket is gone.
    let mut s = std::os::unix::net::UnixStream::connect(&socket).unwrap();
    proto::write_frame(&mut s, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
    let _ = proto::read_frame(&mut s).unwrap();
    handle.join().unwrap().unwrap();
    assert!(!socket.exists(), "a stopped daemon removes its socket");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The client must batch at the caller's page size without reordering: a
/// 64-row page comes back in request order.
#[test]
fn remote_batch_preserves_order() {
    let _env = crate::testlock::env();
    let dir = tmp("order");
    let socket = dir.join("o.sock");
    let Bound::Listening(listener) = server::bind(&socket).unwrap() else {
        panic!("bind");
    };
    let cfg = server::Config {
        socket: socket.clone(),
        model_id: format!("stub-{STUB_DIM}"),
        dim: STUB_DIM,
        idle: Duration::from_secs(5),
    };
    let handle = std::thread::spawn(move || {
        server::serve(
            listener,
            cfg,
            crate::daemon::residents::Residents::with_stub_embedder(Box::new(StubEmbedder::new(
                STUB_DIM,
            ))),
        )
    });
    let mut client =
        RemoteEmbedder::connect(
            &socket,
            &format!("stub-{STUB_DIM}"),
            STUB_DIM,
            crate::infer::RuntimeKind::Ort,
        )
        .unwrap();
    let texts: Vec<String> = (0..crate::store::VecBatch::MAX)
        .map(|i| format!("text {i}"))
        .collect();
    let got = client.embed_batch(&texts).unwrap();
    let want = StubEmbedder::new(STUB_DIM).embed_batch(&texts).unwrap();
    assert_eq!(got, want);

    let mut s = std::os::unix::net::UnixStream::connect(&socket).unwrap();
    proto::write_frame(&mut s, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
    let _ = proto::read_frame(&mut s).unwrap();
    handle.join().unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// `status_json` with nothing listening is a well-formed object with
/// `running:false` — never an error, never a panic.
#[test]
fn status_reports_not_running_for_an_absent_daemon() {
    let _env = crate::testlock::env();
    // SAFETY: test-local; the process has no other thread reading this.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("status");
    let socket = dir.join("absent.sock");
    let json = status_json(Some(&socket));
    assert!(json.starts_with("{\"running\":false"), "{json}");
    assert!(json.ends_with('}'), "{json}");
    assert!(json.contains("\"pid\":null"), "{json}");
    assert!(
        json.contains("absent.sock"),
        "the path is reported anyway: {json}"
    );
    assert_eq!(
        json.matches('{').count(),
        json.matches('}').count(),
        "unbalanced JSON: {json}"
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// With a live daemon, `status_json` reports its pid, uptime and RSS.
#[test]
fn status_reports_a_live_daemon() {
    let _env = crate::testlock::env();
    let dir = tmp("status-live");
    let socket = dir.join("live.sock");
    let Bound::Listening(listener) = server::bind(&socket).unwrap() else {
        panic!("bind");
    };
    let cfg = server::Config {
        socket: socket.clone(),
        model_id: "stub-256".into(),
        dim: STUB_DIM,
        idle: Duration::from_secs(5),
    };
    let handle = std::thread::spawn(move || {
        server::serve(
            listener,
            cfg,
            crate::daemon::residents::Residents::with_stub_embedder(Box::new(StubEmbedder::new(
                STUB_DIM,
            ))),
        )
    });
    let json = status_json(Some(&socket));
    assert!(json.starts_with("{\"running\":true"), "{json}");
    // Brace balance with a LIVE daemon: the absent case asserted this and the live
    // one did not, which is exactly how a stray `}` (and `socket` escaping to the
    // top level) shipped unparseable JSON on the one path that matters.
    assert_eq!(
        json.matches('{').count(),
        json.matches('}').count(),
        "unbalanced JSON with a live daemon: {json}"
    );
    assert!(
        !json.contains("},\"socket\""),
        "`socket` must stay INSIDE the daemon object: {json}"
    );
    assert!(
        json.contains(&format!("\"pid\":{}", std::process::id())),
        "{json}"
    );
    assert!(json.contains(&format!(
        "\"socket\":{}",
        crate::commands::json_str(&socket.display().to_string())
    )));
    let mut s = std::os::unix::net::UnixStream::connect(&socket).unwrap();
    proto::write_frame(&mut s, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
    let _ = proto::read_frame(&mut s).unwrap();
    handle.join().unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// `stop` on a path with no listener is `Ok(false)`, and on a stale node it
/// removes the file so the next `serve` can bind cleanly. The fixture node is
/// fresh, so the start-grace gate is pinned off here; the gate itself — young
/// nodes left alone — is covered in `daemon::stale`'s tests.
#[test]
fn stop_is_idempotent_and_cleans_stale_nodes() {
    let _env = crate::testlock::env();
    // SAFETY: test-local.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    unsafe { std::env::set_var("EGR_TEST_START_GRACE_MS", "0") };
    let dir = tmp("stop");
    let socket = dir.join("gone.sock");
    assert!(!stop(Some(&socket)).unwrap(), "nothing to stop");

    let l = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    drop(l); // leaves the node, no listener
    assert!(socket.exists());
    assert!(!stop(Some(&socket)).unwrap());
    assert!(!socket.exists(), "a stale node must be removed");
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    unsafe { std::env::remove_var("EGR_TEST_START_GRACE_MS") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// `identity()` must agree with what `build_embedder` would load. For the
/// stub this is exact and cheap; the real backends are covered by the
/// daemon's own ping check (a wrong hint is refused, never obeyed).
#[test]
fn identity_of_the_stub_is_fixed() {
    let _env = crate::testlock::env();
    // SAFETY: test-local.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    assert_eq!(
        identity(crate::infer::RuntimeKind::Ort).unwrap(),
        (format!("stub-{STUB_DIM}"), STUB_DIM)
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
}

#[test]
fn query_and_document_kinds_are_distinguished() {
    let _env = crate::testlock::env();
    let mut c = RemoteEmbedder {
        socket: PathBuf::from("/nonexistent.sock"),
        model_id: "stub-256".into(),
        dim: STUB_DIM,
        runtime: crate::infer::RuntimeKind::Ort,
        ceremony: Ceremony::from_env(Kind::Stub),
        socket_ms: AtomicU64::new(0),
        sent: AtomicU64::new(0),
        truncated: AtomicU64::new(0),
        limit: crate::limits::DEFAULT_TOKEN_LIMIT,
    };
    assert_eq!(c.query_input("x"), "x", "stub ceremony is raw");
    // Stub is raw in both directions, so a single text cannot be labelled
    // a query — and that is fine: the tag is diagnostics, not semantics.
    assert!(!c.ceremony_is_query(&["x".to_string()]));
    assert!(!c.ceremony_is_query(&["x".to_string(), "y".to_string()]));
    // The real backends DO distinguish, which is the point of the check.
    let f2 = RemoteEmbedder {
        socket: PathBuf::from("/nonexistent.sock"),
        model_id: "f2llm-80m-q8:aa:bb".into(),
        dim: crate::f2llm::F2LLM_DIM as u32,
        runtime: crate::infer::RuntimeKind::Ort,
        ceremony: Ceremony::from_env(Kind::F2llm),
        socket_ms: AtomicU64::new(0),
        sent: AtomicU64::new(0),
        truncated: AtomicU64::new(0),
        limit: crate::limits::DEFAULT_TOKEN_LIMIT,
    };
    let q = f2.query_input("find auth");
    assert!(f2.ceremony_is_query(&[q.clone()]));
    assert!(!f2.ceremony_is_query(&[f2.chunk_input("/x/a.rs", &q)]));
    // A failed round trip must surface as an error, not an empty vector.
    assert!(c.embed_batch(&["x".to_string()]).is_err());
    let _ = &mut c;
}

/// The deadline policy: a fixed 30 s was 77% consumed by one legal index
/// page (23.2 s at 1,935 tok/s), so these are the numbers a future
/// "simplification" back to a constant must fail.
#[test]
fn embed_timeout_grows_with_payload_and_keeps_a_floor() {
    // 45 bytes ≈ a 15-token query: the floor answers, and the floor is the
    // old constant, so nothing that fits today's budget becomes tighter.
    assert_eq!(embed_timeout(&["x".repeat(45)]), Duration::from_secs(30));
    // A full page of 64 × 700 tokens (2,100 bytes each = 44,800 tokens):
    // 23.2 s measured, 93 s at the 480 tok/s policy.
    let page = vec!["x".repeat(2100); crate::store::VecBatch::MAX];
    assert_eq!(embed_timeout(&page), Duration::from_secs(93));
    // The legal-but-dense case the old constant could not survive:
    // 64 × 1,500 tokens.
    let dense = vec!["x".repeat(4500); crate::store::VecBatch::MAX];
    assert_eq!(embed_timeout(&dense), Duration::from_secs(200));
    // No texts is not a zero deadline either.
    assert_eq!(embed_timeout(&[]), Duration::from_secs(30));
    // Monotone: more bytes never shorten the deadline.
    assert!(embed_timeout(&dense) > embed_timeout(&page));
    // Printed so `-- --nocapture` shows the policy's shape, which is the
    // number a human actually wants when tuning this.
    for (what, texts) in [
        ("15-token query", vec!["x".repeat(45)]),
        ("64x700-token page", page.clone()),
        ("64x1500-token page", dense.clone()),
    ] {
        eprintln!("embed_timeout({what}) = {:?}", embed_timeout(&texts));
    }
}

/// The fallback message keys off this: a deadline that expired on a large
/// page is the expected fallback, while a refusal is not.
#[test]
fn a_socket_deadline_is_recognised_through_the_error_chain() {
    let io = std::io::Error::new(std::io::ErrorKind::WouldBlock, "read timed out");
    assert!(is_timeout(
        &anyhow::Error::new(io).context("read frame body")
    ));
    let io = std::io::Error::new(std::io::ErrorKind::TimedOut, "send timed out");
    assert!(is_timeout(&anyhow::Error::new(io)));
    let absent = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
    assert!(!is_timeout(&anyhow::Error::new(absent).context("connect")));
    assert!(!is_timeout(&anyhow::anyhow!(
        "daemon refused the embed request: model mismatch"
    )));
}

/// The busy refusal MUST be distinguishable from a timeout — that is the
/// client's whole timeout-vs-refusal contract: a timeout falls back but may
/// still be a healthy slow daemon; a busy refusal is an immediate, negative
/// answer about capacity and must never be reported as an expired deadline
/// (the log lines differ, and the abandonment semantics differ). And the one
/// string that IS a busy signal must not be classified as a timeout, nor a
/// model-mismatch refusal as busy.
#[test]
fn a_busy_refusal_is_distinct_from_a_timeout_and_other_refusals() {
    // The exact bail! `RemoteEmbedder::embed_batch` produces for the daemon's
    // queue-full reply, chain and all.
    let busy = anyhow::anyhow!(
        "daemon refused the embed request: embed queue is full (32 pending pages) \
         — this daemon is saturated, not broken — the client falls back in-process"
    );
    assert!(
        is_busy(&busy),
        "the queue-full refusal must classify as busy"
    );
    assert!(!is_timeout(&busy), "a busy refusal is NOT a timeout");
    // Hard refusals are neither busy nor timeouts and stay hard errors.
    let mismatch =
        anyhow::anyhow!("daemon refused the embed request: model mismatch: request is for 'other'");
    assert!(!is_busy(&mismatch));
    assert!(!is_timeout(&mismatch));
    // And a genuine timeout is not busy either — the two classes are disjoint.
    let io = std::io::Error::new(std::io::ErrorKind::WouldBlock, "read timed out");
    assert!(!is_busy(&anyhow::Error::new(io).context("read frame body")));
}

/// [`scan_fleet`]: both default dirs must be scanned — a daemon lives in
/// whichever dir its parent resolved (XDG set or not), not in whichever this
/// process would — and `EGR_TEST_FLEET_DIRS` replaces the list so tests stay
/// off the developer's real sockets.
#[test]
fn fleet_dirs_covers_both_default_homes_and_the_test_override() {
    let _env = crate::testlock::env();
    // SAFETY: test-local; removed before any assertion can panic so a
    // later test never inherits the fake XDG dir.
    unsafe { std::env::set_var("XDG_RUNTIME_DIR", "/tmp/egr-test-xdg") };
    let mut dirs = crate::daemon::socket::fleet_dirs();
    unsafe { std::env::remove_var("XDG_RUNTIME_DIR") };
    assert!(
        dirs.contains(&PathBuf::from("/tmp/egr-test-xdg/egr")),
        "{dirs:?}"
    );
    // No XDG now: the /tmp fallback must still be a candidate — both homes,
    // always, because a daemon lives in the dir its parent resolved.
    dirs = crate::daemon::socket::fleet_dirs();
    assert_eq!(dirs, [PathBuf::from("/tmp/egr-1000")], "{dirs:?}");

    // The override REPLACES, not extends: `--stop --all` on a test machine
    // must not sweep a developer's real /tmp socket.
    unsafe { std::env::set_var("EGR_TEST_FLEET_DIRS", "/tmp/fleet1/:/tmp/fleet2") };
    let dirs = crate::daemon::socket::fleet_dirs();
    unsafe { std::env::remove_var("EGR_TEST_FLEET_DIRS") };
    assert_eq!(
        dirs,
        [PathBuf::from("/tmp/fleet1/"), PathBuf::from("/tmp/fleet2")]
    );

    // The list is deduplicated: the same dir twice would double-probe every
    // node and duplicate lines in the report.
    unsafe { std::env::set_var("EGR_TEST_FLEET_DIRS", "/tmp/a:/tmp/a") };
    let dirs = crate::daemon::socket::fleet_dirs();
    unsafe { std::env::remove_var("EGR_TEST_FLEET_DIRS") };
    assert_eq!(dirs.len(), 1, "{dirs:?}");
}

/// `scan_fleet` over a real dir: a live stub daemon is listed with pid and
/// model; a `not.sock` file and a refused young node are skipped with a note
/// and NEVER unlinked (fleet listing is a read — the age-gate decision
/// belongs to `serve`/`--stop`, not to a report).
#[test]
fn fleet_scan_lists_a_live_daemon_and_leaves_a_young_corpse_alone() {
    let _env = crate::testlock::env();
    // SAFETY: test-local.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("fleet-live");
    let live = dir.join("live.sock");
    let Bound::Listening(listener) = server::bind(&live).unwrap() else {
        panic!("bind");
    };
    let cfg = server::Config {
        socket: live.clone(),
        model_id: format!("stub-{STUB_DIM}"),
        dim: STUB_DIM,
        idle: Duration::from_secs(30),
    };
    let handle = std::thread::spawn(move || {
        server::serve(
            listener,
            cfg,
            crate::daemon::residents::Residents::with_stub_embedder(Box::new(StubEmbedder::new(
                STUB_DIM,
            ))),
        )
    });
    // A young refused node (bind+drop — deliberately younger than any
    // grace) and a non-socket file: both must survive the scan untouched.
    let l = std::os::unix::net::UnixListener::bind(dir.join("corpse.sock")).unwrap();
    drop(l);
    std::fs::write(dir.join("notes.txt"), b"not a socket").unwrap();

    let fleet = super::lifecycle::scan_fleet_dirs(std::slice::from_ref(&dir));
    let live_row = fleet
        .iter()
        .find(|(s, _)| s == &live)
        .unwrap_or_else(|| panic!("the live daemon must be listed: {fleet:?}"));
    let info = live_row
        .1
        .as_ref()
        .expect("a live daemon must answer stats");
    assert_eq!(info.pid, std::process::id());
    assert_eq!(info.default_model_id, format!("stub-{STUB_DIM}"));
    assert_eq!(info.socket, live);
    assert!(
        dir.join("corpse.sock").exists(),
        "a scan is a read; refused nodes stay"
    );
    assert!(
        dir.join("notes.txt").exists(),
        "a scan never touches other files"
    );
    assert_eq!(
        fleet.iter().filter(|(s, _)| s == &live).count(),
        1,
        "exactly one row per live socket"
    );

    let mut s = std::os::unix::net::UnixStream::connect(&live).unwrap();
    proto::write_frame(&mut s, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
    let _ = proto::read_frame(&mut s).unwrap();
    handle.join().unwrap().unwrap();
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// `stop_all` through the seam: stopped / skipped / failure are all
/// reported, never conflated — a sweep that stopped 1 of 2 and said
/// "stopped 2" (or errored out on the third) would be a silent lie.
#[test]
fn stop_all_reports_each_daemon_individually() {
    let _env = crate::testlock::env();
    // SAFETY: test-local.
    unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
    let dir = tmp("stopall");
    let sock = dir.join("a.sock");
    let Bound::Listening(listener) = server::bind(&sock).unwrap() else {
        panic!("bind");
    };
    let cfg = server::Config {
        socket: sock.clone(),
        model_id: format!("stub-{STUB_DIM}"),
        dim: STUB_DIM,
        idle: Duration::from_secs(30),
    };
    let handle = std::thread::spawn(move || {
        server::serve(
            listener,
            cfg,
            crate::daemon::residents::Residents::with_stub_embedder(Box::new(StubEmbedder::new(
                STUB_DIM,
            ))),
        )
    });
    let l = std::os::unix::net::UnixListener::bind(dir.join("young.sock")).unwrap();
    drop(l);

    // The seam takes the dirs directly, so the sweep is pointed ONLY at
    // this test's dir — it can never stop a developer's real daemon.
    let outcomes = super::lifecycle::stop_all_dirs(std::slice::from_ref(&dir), true);
    handle.join().unwrap().unwrap();
    let stopped = outcomes
        .iter()
        .filter(|(_, o)| matches!(o, StopAllOutcome::Stopped))
        .count();
    let skipped = outcomes
        .iter()
        .filter(|(_, o)| matches!(o, StopAllOutcome::NotAnswering))
        .count();
    assert_eq!(stopped, 1, "the live daemon must be stopped: {outcomes:?}");
    assert_eq!(skipped, 1, "the refused node must be skipped: {outcomes:?}");
    assert!(!sock.exists(), "a stopped daemon removes its socket");
    assert!(
        dir.join("young.sock").exists(),
        "a skipped node is untouched"
    );
    unsafe { std::env::remove_var("EGR_EMBEDDER") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// The fleet JSON object's shape, pinned at its producer: balanced braces
/// and the exact documented field set order, so an agent's parser fails
/// here first, not in the field.
#[test]
fn fleet_json_shape_is_documented() {
    let daemon = DaemonInfo {
        pid: 4021,
        uptime_s: 17,
        rss_mb: 232,
        requests_served: 3,
        // A CPU-only daemon holds no VRAM: 0, not null. `vram_peak_mb` is the
        // high-water mark, which is the bigger number here on purpose.
        vram_mb: Some(0),
        vram_peak_mb: Some(896),
        default_model_id: "my-model".into(),
        socket: PathBuf::from("/tmp/egr-1000/m.sock"),
        // One row, so the test pins the resident table's shape as well as the
        // envelope: a multi-model daemon's whole point is that this table
        // exists, and an empty one would not catch a field rename.
        residents: vec![crate::daemon::residents::ResidentInfo {
            label: "f2llm-80m".into(),
            kind: "embedder",
            model_id: "f2llm-80m-q8:abc:def".into(),
            runtime: "ort",
            idle_s: 4,
        }],
    };
    let json = daemon.json_obj(Path::new("/tmp/egr-1000/m.sock"));
    // No daemon-level `model_id`: the daemon holds a SET of models, so that
    // field could only ever name one of them and mislead a client about the
    // rest. `residents` is the answer, and `default_model_id` is not printed.
    assert_eq!(
        json,
        "{\"running\":true,\"pid\":4021,\"uptime_s\":17,\"rss_mb\":232,\
 \"requests_served\":3,\"vram_mb\":0,\"vram_peak_mb\":896,\
 \"socket\":\"/tmp/egr-1000/m.sock\",\
 \"residents\":[{\"model\":\"f2llm-80m\",\"kind\":\"embedder\",\
 \"model_id\":\"f2llm-80m-q8:abc:def\",\"runtime\":\"ort\",\"idle_s\":4}]}"
    );
    assert!(
        !json.contains("my-model"),
        "the ping identity must not leak into the fleet object: {json}"
    );
    assert_eq!(json.matches('{').count(), json.matches('}').count());

    // The `status --fleet` envelope is one object: `{"fleet":[...]}`, empty
    // when nothing is running (absence is an answer, never an error).
    for fleet in ["", "{\"pid\":1}"] {
        let line = format!("{{\"fleet\":[{fleet}]}}");
        assert_eq!(line.matches('{').count(), line.matches('}').count());
    }
}

#[test]
fn short_error_is_one_bounded_line() {
    let e = anyhow::anyhow!("first line\nsecond line");
    assert_eq!(short(&e), "first line");
    let long = "x".repeat(500);
    let s = short(&anyhow::anyhow!("{long}"));
    assert!(
        s.ends_with('…') && s.chars().count() <= 201,
        "{}",
        s.chars().count()
    );
}

/// THE DEFECT THIS FIXES, end to end: a daemon whose CONFIGURED default is one
/// model must still accept a client holding another.
///
/// Reproduced before the fix: with an f2llm daemon running,
/// `--judge embedder --embedder gemma` printed "serves model 'f2llm…', not
/// 'gemma…' — starting one", could not spawn (bind is the mutex), and loaded
/// gemma in-process at 2,428 ms. `ping` answered with `cfg.model_id` and nothing
/// else, so a multi-model daemon was indistinguishable from a single-model one.
///
/// Here the default is a fake f2llm id and the client asks for the stub the
/// daemon genuinely holds: the attach must succeed, and the embed must be served
/// by the resident rather than refused. A model the daemon does NOT advertise is
/// still refused by name (pinned next door).
#[test]
fn a_non_default_model_attaches_to_a_multi_model_daemon() {
    let _env = crate::testlock::env();
    let dir = tmp("attach");
    let socket = dir.join("a.sock");
    let Bound::Listening(listener) = server::bind(&socket).unwrap() else {
        panic!("temp socket must bind");
    };
    // The daemon's DEFAULT is not the model the client wants — that is the whole
    // shape of the bug. The resident table still holds the stub.
    let cfg = server::Config {
        socket: socket.clone(),
        model_id: "f2llm-80m-q8:dead:beef".into(),
        dim: 768,
        idle: Duration::from_secs(5),
    };
    let handle = std::thread::spawn(move || {
        server::serve(
            listener,
            cfg,
            crate::daemon::residents::Residents::with_stub_embedder(Box::new(StubEmbedder::new(
                STUB_DIM,
            ))),
        )
    });

    let stub = format!("stub-{STUB_DIM}");
    let mut client =
        RemoteEmbedder::connect(&socket, &stub, STUB_DIM, crate::infer::RuntimeKind::Ort)
            .expect("a model this daemon advertises must attach, even when it is not the default");
    assert_eq!(client.model_id(), stub);
    let texts: Vec<String> = vec!["alpha".into(), "beta".into()];
    assert_eq!(
        client.embed_batch(&texts).unwrap(),
        StubEmbedder::new(STUB_DIM).embed_batch(&texts).unwrap(),
        "the attached client must be served by the resident, bit-identically"
    );

    let mut s = std::os::unix::net::UnixStream::connect(&socket).unwrap();
    proto::write_frame(&mut s, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
    let _ = proto::read_frame(&mut s).unwrap();
    handle.join().unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
