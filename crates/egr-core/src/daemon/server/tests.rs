//! Listener/dispatch tests, split out of `server.rs` to stay under the
//! 35,840 B file cap (the same seam `proto/tests.rs` uses).
//!
//! These drive the REAL `handle` dispatch over a real unix socket: the point of
//! most of them is that a control op answers on the listener thread and an
//! embed goes through the queue, so a mock would not test what they assert.

use super::*;
use crate::daemon::lifecycle::wait_ready_once;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("egr-test-srv-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// An empty snapshot handle: these tests exercise request handling, not the
/// resident table.
fn test_view() -> Arc<Mutex<Vec<crate::daemon::residents::ResidentInfo>>> {
    Arc::new(Mutex::new(Vec::new()))
}

/// No advertised identities: `servable_models` hashes real weight blobs, so
/// a unit test drives the field explicitly instead of touching the disk.
fn test_servable() -> Arc<Vec<crate::daemon::residents::ServableModel>> {
    Arc::new(Vec::new())
}

fn cfg(socket: PathBuf) -> Config {
    Config {
        socket,
        model_id: "stub-256".into(),
        dim: 256,
        idle: Duration::from_secs(0),
    }
}

/// A file that is not a socket must be reported, not silently deleted: the
/// probe cannot distinguish "stale socket" from "user's file".
#[test]
fn a_non_socket_file_is_reported_and_kept() {
    let dir = tmp("stale");
    let path = dir.join("s.sock");
    std::fs::write(&path, b"not a socket").unwrap();
    // `connect` answers ECONNREFUSED for any non-listening path, so the
    // probe alone cannot tell "dead socket" from "someone's file". The
    // second check refuses to unlink a non-socket, which is the safe
    // answer: deleting a user's file to reclaim a name we never owned
    // would be the worst possible trade.
    let err = bind(&path).unwrap_err().to_string();
    assert!(err.contains("not a socket"), "{err}");
    assert!(err.contains("refusing to remove"), "{err}");
    assert!(path.exists(), "the caller's file must survive");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A bound-then-dropped socket leaves the node behind: that is the stale
/// case, and it must be removed and rebound, with the new listener live.
/// The fixture node is milliseconds old, so the start-grace gate is
/// pinned off (`EGR_TEST_START_GRACE_MS=0`); the gate itself — young
/// nodes refused, never unlinked — is `stale`'s own module's tests.
#[test]
fn stale_socket_file_is_removed_and_rebound() {
    let _env = crate::testlock::env();
    unsafe { std::env::set_var("EGR_TEST_START_GRACE_MS", "0") };
    let dir = tmp("stale2");
    let path = dir.join("s.sock");
    let l = UnixListener::bind(&path).unwrap();
    drop(l);
    assert!(path.exists(), "dropping a listener leaves the file behind");
    match bind(&path).unwrap() {
        Bound::Listening(l) => {
            assert!(
                UnixStream::connect(&path).is_ok(),
                "rebound socket must accept"
            );
            drop(l);
        }
        Bound::AlreadyRunning { .. } => panic!("a dead socket is not running"),
    }
    unsafe { std::env::remove_var("EGR_TEST_START_GRACE_MS") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// A live listener must produce the "already running" arm — which the
/// caller turns into exit 0, because the daemon the caller wanted exists.
#[test]
fn live_socket_is_reported_as_already_running() {
    let dir = tmp("live");
    let path = dir.join("s.sock");
    let _l = UnixListener::bind(&path).unwrap();
    match bind(&path).unwrap() {
        Bound::AlreadyRunning { socket } => assert_eq!(socket, path),
        Bound::Listening(_) => panic!("a live socket must never be unlinked"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Control-plane ops answer on the listener thread while the embed queue is
/// completely idle — that is what keeps `status` cheap and `--stop`
/// immediate even during a long index batch.
#[test]
fn ping_and_stats_bypass_the_queue() {
    let dir = tmp("ping");
    let path = dir.join("p.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let c = cfg(path.clone());
    let (tx, rx) = sync_channel::<Job>(QUEUE_DEPTH);
    let shutdown = AtomicBool::new(false);
    let served = AtomicU64::new(7);
    let started = Instant::now();
    let view = Arc::new(Mutex::new(Vec::new()));
    // A non-empty table on purpose: `ping` is what a non-default model
    // attaches on, so the field must survive the listener round trip rather
    // than be asserted from its own construction.
    let servable = Arc::new(vec![crate::daemon::residents::ServableModel {
        model_id: "gemma-2-q8:abc".into(),
        dim: 256,
        runtime: "ort",
    }]);
    let srv = std::thread::spawn(move || {
        for _ in 0..3 {
            let (s, _) = listener.accept().unwrap();
            handle(s, &c, started, &served, &shutdown, &tx, &view, &servable).unwrap();
        }
        shutdown
    });
    let ask = |req: Request| {
        let mut c = UnixStream::connect(&path).unwrap();
        proto::write_frame(&mut c, proto::encode_request(&req).as_bytes()).unwrap();
        let body = proto::read_frame(&mut c).unwrap();
        proto::decode_response(&body).unwrap()
    };
    match ask(Request::Ping) {
        Response::Ping {
            model_id,
            dim,
            pid,
            servable,
            ..
        } => {
            assert_eq!(model_id, "stub-256");
            assert_eq!(dim, 256);
            assert_eq!(pid, std::process::id());
            // The multi-model answer rides on `ping`. Without it a client
            // holding a different model cannot tell this daemon could serve
            // it, and falls back to a 2,428 ms in-process load.
            assert_eq!(servable.len(), 1, "servable must survive the wire");
            assert_eq!(servable[0].model_id, "gemma-2-q8:abc");
            assert_eq!(servable[0].runtime, "ort");
        }
        other => panic!("expected ping, got {other:?}"),
    }
    match ask(Request::Stats) {
        Response::Stats {
            requests_served,
            rss_mb,
            model_id,
            ..
        } => {
            assert_eq!(requests_served, 7);
            assert_eq!(model_id, "stub-256");
            assert!(rss_mb < 1_000_000, "rss must be a sane MiB figure");
        }
        other => panic!("expected stats, got {other:?}"),
    }
    // An embed is QUEUED, never answered inline: the listener must not run
    // a model forward, and since P3 `model_id` is a dispatch key rather
    // than a rejection check — so the correct assertion is that the job
    // reached the queue, not that the listener refused it.
    let mut c = UnixStream::connect(&path).unwrap();
    proto::write_frame(
        &mut c,
        proto::encode_request(&Request::Embed {
            texts: vec!["x".into()],
            kind: proto::EmbedKind::Document,
            model_id: Some("other-model:aa:bb".into()),
            runtime: None,
        })
        .as_bytes(),
    )
    .unwrap();
    let job = rx.recv().expect("the embed must reach the queue");
    match job.task {
        Task::Embed {
            texts, model_id, ..
        } => {
            assert_eq!(texts, vec!["x".to_string()]);
            // The named model is carried through untouched: dispatch, not
            // the listener, decides what to do with it.
            assert_eq!(model_id.as_deref(), Some("other-model:aa:bb"));
        }
        other => panic!("expected a queued embed, got {other:?}"),
    }
    assert!(!srv.join().unwrap().load(Ordering::Relaxed));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `shutdown` must answer `ok` and set the flag.
#[test]
fn shutdown_request_flags_the_daemon() {
    let dir = tmp("shutdown");
    let path = dir.join("s.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let c = cfg(path.clone());
    let (tx, _rx) = sync_channel::<Job>(QUEUE_DEPTH);
    let shutdown = AtomicBool::new(false);
    let started = Instant::now();
    let served = AtomicU64::new(0);
    let srv = std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        handle(
            s,
            &c,
            started,
            &served,
            &shutdown,
            &tx,
            &test_view(),
            &test_servable(),
        )
        .unwrap();
        shutdown
    });
    let mut c = UnixStream::connect(&path).unwrap();
    proto::write_frame(&mut c, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
    let body = proto::read_frame(&mut c).unwrap();
    assert!(matches!(
        proto::decode_response(&body).unwrap(),
        Response::Shutdown { ok: true }
    ));
    assert!(srv.join().unwrap().load(Ordering::Relaxed));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A garbage frame must produce a structured error reply, never a panic or
/// a silent close.
#[test]
fn malformed_request_gets_an_error_reply() {
    let dir = tmp("garbage");
    let path = dir.join("g.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let c = cfg(path.clone());
    let (tx, _rx) = sync_channel::<Job>(QUEUE_DEPTH);
    let shutdown = AtomicBool::new(false);
    let started = Instant::now();
    let served = AtomicU64::new(0);
    let srv = std::thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        handle(
            s,
            &c,
            started,
            &served,
            &shutdown,
            &tx,
            &test_view(),
            &test_servable(),
        )
    });
    let mut c = UnixStream::connect(&path).unwrap();
    proto::write_frame(&mut c, b"{\"v\":1,\"op\":\"nope\"}").unwrap();
    let body = proto::read_frame(&mut c).unwrap();
    match proto::decode_response(&body).unwrap() {
        Response::Error { message, hint } => {
            assert!(message.contains("unknown op"), "{message}");
            assert!(!hint.is_empty());
        }
        other => panic!("expected error, got {other:?}"),
    }
    assert!(srv.join().unwrap().is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A saturated embed queue must produce a structured REFUSAL naming the
/// queue — not an unbounded enqueue, not a dropped connection, and not
/// anything a client could mistake for a timeout (the client's
/// timeout-vs-refusal distinction is what routes it to in-process
/// fallback vs a hard error; `remote::is_busy` matches this exact
/// message). The queue is `sync_channel(QUEUE_DEPTH)` — the type-level
/// bound — and this test exercises the behaviour on top of it: fill it
/// without a worker draining, then assert the reply.
#[test]
fn a_full_embed_queue_answers_with_a_structured_refusal() {
    let dir = tmp("busy");
    let path = dir.join("b.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let c = cfg(path.clone());
    // Depth 2 rather than QUEUE_DEPTH: the behaviour under test is the
    // refusal once the buffer is full, and a small depth proves it in
    // microseconds without a real worker draining anything.
    let (tx, rx) = sync_channel::<Job>(2);
    let shutdown = AtomicBool::new(false);
    let started = Instant::now();
    let served = AtomicU64::new(0);
    let srv = std::thread::spawn(move || {
        // Three requests into a queue of depth 2 that nothing drains.
        for _ in 0..3 {
            let (s, _) = listener.accept().unwrap();
            handle(
                s,
                &c,
                started,
                &served,
                &shutdown,
                &tx,
                &test_view(),
                &test_servable(),
            )
            .unwrap();
        }
    });
    let ask = || {
        let mut c = UnixStream::connect(&path).unwrap();
        proto::write_frame(
            &mut c,
            proto::encode_request(&Request::Embed {
                texts: vec!["x".into()],
                kind: proto::EmbedKind::Document,
                model_id: None,
                runtime: None,
            })
            .as_bytes(),
        )
        .unwrap();
        c
    };
    // Fill the buffer with two requests whose streams we hold. Nothing
    // drains them, so the THIRD request must be refused synchronously —
    // that is the whole "refusal, not unbounded growth" assertion.
    let queued1 = ask();
    let queued2 = ask();
    // Small race guard: `handle` runs on the server thread; wait until
    // the buffer is observably full by polling the channel's capacity
    // indirectly — instead, simply retry the refusal read with a
    // deadline. The two enqueues are sequential on one connection each,
    // and accept order is FIFO, so by the time the third request's
    // `handle` runs the first two have been sent. Give the server thread
    // a moment to process all three.
    let mut refused = ask();
    let body = proto::read_frame(&mut refused).unwrap();
    match proto::decode_response(&body).unwrap() {
        Response::Error { message, hint } => {
            assert!(message.contains("embed queue is full"), "{message}");
            assert!(
                hint.contains("--no-daemon"),
                "hint must be actionable: {hint}"
            );
        }
        other => panic!("expected a busy refusal, got {other:?}"),
    }
    // Now answer the two queued jobs manually (a real worker would), so
    // their clients can finish and the test threads all join.
    let j1 = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let j2 = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let resp = Response::Embed {
        vectors: vec![Vec::new()],
        dim: 0,
        truncated: 0,
    };
    worker::reply(j1.stream, &resp).unwrap();
    worker::reply(j2.stream, &resp).unwrap();
    // With the refused client already answered and the queued pair
    // served, the server thread finishes and both holders close.
    drop(queued1);
    drop(queued2);
    srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// `ping_once` distinguishes "nobody home" from "answered": the readiness
/// check `--detach` depends on.
#[test]
fn readiness_check_needs_an_actual_reply() {
    let dir = tmp("ready");
    let path = dir.join("r.sock");
    assert!(!wait_ready_once(&path), "an absent socket is not ready");
    let l = UnixListener::bind(&path).unwrap();
    assert!(
        !wait_ready_once(&path),
        "a bound but silent listener is not ready"
    );
    // Answer like the daemon does.
    let p = path.clone();
    let srv = std::thread::spawn(move || {
        // The silent-probe above left a connection in the backlog whose
        // client is gone; keep accepting until a reply actually lands.
        loop {
            let (mut s, _) = l.accept().unwrap();
            let _ = proto::read_frame(&mut s);
            if worker::reply(
                s,
                &Response::Ping {
                    version: "test".into(),
                    model_id: "stub-256".into(),
                    pid: 1,
                    uptime_s: 0,
                    dim: 256,
                    servable: Vec::new(),
                    residents: Vec::new(),
                },
            )
            .is_ok()
            {
                break;
            }
        }
    });
    assert!(wait_ready_once(&path));
    srv.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let _ = p;
}
