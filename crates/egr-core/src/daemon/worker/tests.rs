//! Worker loop tests (split out of `worker.rs` for the 35 KB cap).
//!
//! The seam is the existing `#[cfg(test)] mod tests`: nothing here reaches
//! past `use super::*`, so the move is a pure one.

use super::*;
use crate::embedder::StubEmbedder;
use std::sync::mpsc::channel;

fn worker(idle: Duration, sock: std::path::PathBuf) -> Worker {
    worker_with_bound_id(idle, sock, None)
}

fn worker_with_bound_id(
    idle: Duration,
    sock: std::path::PathBuf,
    bound_id: Option<(u64, u64)>,
) -> Worker {
    Worker {
        residents: crate::daemon::residents::Residents::with_stub_embedder(Box::new(
            StubEmbedder::new(8),
        )),
        idle,
        shutdown: Arc::new(AtomicBool::new(false)),
        served: Arc::new(AtomicU64::new(0)),
        worker_done: Arc::new(AtomicBool::new(false)),
        socket: sock,
        bound_id,
        // Unit harness: return the reason, never exit the test process.
        self_exit: false,
    }
}

/// The worker must answer every queued job with one vector per text, and
/// stop cleanly when the queue closes. This is the scheduling contract in
/// miniature: no reordering, no batching.
#[test]
fn worker_serves_queued_jobs_in_order_and_stops_on_close() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::env_shared();
    let dir = std::env::temp_dir().join(format!("egr-test-worker-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("w.sock");
    let listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();

    let (tx, rx) = channel();
    let w = worker(Duration::from_secs(0), sock.clone());
    let served = w.served.clone();
    let handle = std::thread::spawn(move || run(rx, w));

    // Two clients queue up; the worker must serve both.
    let mut streams = Vec::new();
    for text in ["first", "second"] {
        let mut c = std::os::unix::net::UnixStream::connect(&sock).unwrap();
        let (s, _) = listener.accept().unwrap();
        proto::write_frame(
            &mut c,
            proto::encode_request(&proto::Request::Embed {
                texts: vec![text.to_string()],
                kind: proto::EmbedKind::Document,
                model_id: None,
                runtime: None,
            })
            .as_bytes(),
        )
        .unwrap();
        tx.send(Job {
            stream: s,
            task: Task::Embed {
                texts: vec![text.to_string()],
                model_id: Some("stub-8".into()),
                runtime: None,
            },
        })
        .unwrap();
        streams.push(c);
    }
    drop(tx);
    for (i, mut c) in streams.into_iter().enumerate() {
        let body = proto::read_frame(&mut c).unwrap();
        match proto::decode_response(&body).unwrap() {
            Response::Embed {
                vectors,
                dim,
                truncated,
            } => {
                assert_eq!(dim, 8);
                assert_eq!(vectors.len(), 1);
                assert_eq!(vectors[0].len(), 8, "row {i}");
                assert_eq!(truncated, 0, "a stub has no token cap to exceed");
            }
            other => panic!("expected vectors, got {other:?}"),
        }
    }
    // Queue closed -> worker exits with the "listener closed" reason.
    assert!(matches!(handle.join().unwrap(), Stop::ChannelClosed));
    assert_eq!(served.load(Ordering::Relaxed), 2);
    drop(listener);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Idle expiry must actually end the worker, and it must not wait a full
/// idle window when the queue is empty (hence the TICK clamp).
#[test]
fn worker_stops_on_idle_deadline() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::env_shared();
    let dir = std::env::temp_dir().join(format!("egr-test-idle-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("i.sock");
    let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let (tx, rx) = channel::<Job>();
    let handle = std::thread::spawn(move || run(rx, worker(Duration::from_millis(60), sock)));
    // Hold the sender so the channel is NOT disconnected: the only way out
    // is the idle deadline.
    let stop = handle.join().unwrap();
    assert_eq!(stop, Stop::Idle);
    drop(tx);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A shutdown flag must end the worker once the queue drains (here: it is
/// already empty). The signal arm is covered by the listener test below,
/// because the flag is process-global and cannot be scoped to one test
/// without poisoning every other daemon in the same binary.
#[test]
fn worker_honours_shutdown() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::env_shared();
    let dir = std::env::temp_dir().join(format!("egr-test-flag-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("f.sock");
    let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let mut w = worker(Duration::from_secs(0), sock);
    w.shutdown = Arc::new(AtomicBool::new(true));
    let (tx, rx) = channel::<Job>();
    let handle = std::thread::spawn(move || run(rx, w));
    // The real listener drops the sender after it sees the flag.
    std::thread::sleep(Duration::from_millis(20));
    drop(tx);
    let stop = handle.join().unwrap();
    assert_eq!(stop, Stop::Requested, "reason: {}", stop.reason());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A queued job must still be answered after a shutdown flag arrives — that
/// is the difference between draining and aborting.
#[test]
fn shutdown_drains_queued_work() {
    // Reads process-global EGR_* knobs through the code under test, so it
    // depends on the env writers: hold the READ lock (src/testlock.rs).
    let _env = crate::testlock::env_shared();
    let dir = std::env::temp_dir().join(format!("egr-test-drain-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("d.sock");
    let listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let mut w = worker(Duration::from_secs(0), sock.clone());
    w.shutdown = Arc::new(AtomicBool::new(true));
    let (tx, rx) = channel::<Job>();
    let handle = std::thread::spawn(move || run(rx, w));

    let mut c = std::os::unix::net::UnixStream::connect(&sock).unwrap();
    let (s, _) = listener.accept().unwrap();
    tx.send(Job {
        stream: s,
        task: Task::Embed {
            texts: vec!["queued".into()],
            model_id: None,
            runtime: None,
        },
    })
    .unwrap();
    drop(tx);

    let body = proto::read_frame(&mut c).unwrap();
    match proto::decode_response(&body).unwrap() {
        Response::Embed { vectors, .. } => assert_eq!(vectors.len(), 1),
        other => panic!("drain must answer, got {other:?}"),
    }
    assert_eq!(handle.join().unwrap(), Stop::Requested);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A `Score` reply must carry what THIS request lost, not the resident
/// scorer's lifetime total.
///
/// The scorer lives as long as the residency does, so a lifetime counter
/// makes one oversized query poison every later caller: the client compares
/// the reply against the mark it took before its call, sees a nonzero
/// count, and refuses a perfectly good query. Measured on the real binary
/// before the delta was added: an oversized query refused, and the next
/// ordinary `quick` was refused too ("the daemon reported 120 texts cut").
#[test]
fn a_score_reply_reports_only_its_own_cuts() {
    struct CutScorer {
        cut: u64,
        /// Cuts this scorer will add on its NEXT `score` call.
        cut_now: u64,
    }
    impl crate::judge::Scorer for CutScorer {
        fn name(&self) -> &str {
            "cut-scorer"
        }
        fn source(&self) -> &'static str {
            "rerank"
        }
        fn score(&mut self, pairs: &[crate::judge::Pair<'_>]) -> anyhow::Result<Vec<f32>> {
            // The cut happens DURING the call, which is the only way the
            // delta can be nonzero: `since` is taken before it.
            self.cut += self.cut_now;
            Ok(vec![0.0; pairs.len()])
        }
        fn truncated(&self) -> crate::limits::Truncated {
            crate::limits::Truncated {
                count: self.cut,
                limit: 2048,
                ..crate::limits::Truncated::default()
            }
        }
    }

    fn count(s: &CutScorer) -> u64 {
        crate::judge::Scorer::truncated(s).count
    }

    // A caller arrives after an earlier request already cut 40 texts. The
    // resident's lifetime counter is 40 and this request cuts none.
    let mut s = CutScorer {
        cut: 40,
        cut_now: 0,
    };
    match score_response(&mut s, "q", &["a".to_string()]) {
        Response::Score { truncated, .. } => assert_eq!(
            truncated, 0,
            "a clean request must not inherit the previous caller's cuts"
        ),
        other => panic!("expected a score reply, got {other:?}"),
    }

    // This request cuts 2 of its own; the reply must say 2, not 42.
    s.cut_now = 2;
    match score_response(&mut s, "q", &["a".to_string()]) {
        Response::Score { truncated, .. } => assert_eq!(
            truncated, 2,
            "the reply must be the delta, not the resident's lifetime total"
        ),
        other => panic!("expected a score reply, got {other:?}"),
    }
    assert_eq!(count(&s), 42, "the scorer keeps the lifetime count");
}

#[test]
fn rss_is_reported_or_honestly_unknown() {
    match rss_mb() {
        Some(mb) => assert!(mb > 0, "a live process has resident memory"),
        None => assert!(!cfg!(target_os = "linux")),
    }
}

/// The orphan verdict, on the three filesystem states that matter:
/// same inode = ours; different inode = someone else's node; missing node
/// = not a verdict (the daemon's own shutdown unlinks it too).
#[test]
fn orphan_check_compares_the_bound_inode_not_existence() {
    let dir = std::env::temp_dir().join(format!("egr-test-orphan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("o.sock");
    let l = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let ours = inode_of(&std::fs::metadata(&sock).unwrap());

    assert!(
        !is_orphaned(&sock, None),
        "no bound id captured: not a verdict"
    );
    assert!(
        !is_orphaned(&sock, Some(ours)),
        "our own inode is not orphaning"
    );

    // Rename our node out of the way, bind a dummy node at the same path:
    // a different (dev, ino) that answers to the same name.
    std::fs::rename(&sock, dir.join("ours.sock")).unwrap();
    let _dummy = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    assert!(
        is_orphaned(&sock, Some(ours)),
        "a replaced inode at the path IS orphaning"
    );

    // Node gone entirely (shutdown unlinks it): not a verdict either way.
    std::fs::remove_file(&sock).unwrap();
    assert!(!is_orphaned(&sock, Some(ours)));
    drop(_dummy);
    drop(l);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A live worker must actually stop with the loud reason after its node is
/// replaced — the countdown version of the 12:20 observation, asserted
/// fast via `EGR_TEST_ORPHAN_CHECK_MS`.
#[test]
fn a_worker_whose_node_is_replaced_stops_as_orphaned() {
    let _env = crate::testlock::env();
    unsafe { std::env::set_var("EGR_TEST_ORPHAN_CHECK_MS", "50") };
    let dir = std::env::temp_dir().join(format!("egr-test-orphaned-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("o.sock");
    let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let bound = inode_of(&std::fs::metadata(&sock).unwrap());

    let runner = std::thread::spawn({
        let sock = sock.clone();
        move || {
            run(
                std::sync::mpsc::channel::<Job>().1,
                worker_with_bound_id(Duration::from_secs(0), sock, Some(bound)),
            )
        }
    });
    // Replace the node out from under the running worker.
    std::thread::sleep(Duration::from_millis(120));
    std::fs::remove_file(&sock).unwrap();
    let _dummy = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let stop = runner.join().unwrap();
    assert_eq!(stop, Stop::Orphaned, "reason: {}", stop.reason());
    unsafe { std::env::remove_var("EGR_TEST_ORPHAN_CHECK_MS") };
    drop(_dummy);
    let _ = std::fs::remove_dir_all(&dir);
}
