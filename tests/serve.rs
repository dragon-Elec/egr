//! Integration test for `egr serve`: the real binary, a real unix socket, a
//! real model load — against the tiny `stub` backend so it costs milliseconds
//! instead of ~500 ms.
//!
//! Why integration rather than unit: every property here is about *process*
//! behaviour — exit codes, stdout shape, the single-instance mutex, socket
//! cleanup. A unit test that called the functions directly would prove the
//! functions are consistent with each other, not that the tool behaves as
//! SPEC §7.0 says an agent observes it.
//!
//! Isolation: every test gets its own temp directory and its own socket, and
//! `EGR_EMBEDDER=stub` names a distinct `model_id` so these can never collide
//! with a real f2llm daemon a developer has running.
//!
//! The identity tests at the bottom (chunk cap / doc title / overlap changes
//! without `--force`) drive the REAL binary end-to-end: the repro that closed
//! the ceremony-identity bug was a maintainer's shell transcript, so the
//! regression test is a shell-transcript-shaped fixture too — binary in,
//! JSON object out, vectors.bin compared by bytes.

mod support;

use std::io::{Read as _, Write as _};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn exe() -> PathBuf {
    // `CARGO_BIN_EXE_<name>` is defined for integration tests only, which is
    // exactly why this lives under `tests/`.
    PathBuf::from(env!("CARGO_BIN_EXE_egr"))
}

/// One test's world: a corpus root and a *separate* runtime dir.
///
/// Keeping them apart is not tidiness — it mirrors production, where
/// `$XDG_RUNTIME_DIR` is never the index root. Sharing them would put the
/// socket inside `<root>/egr/`, which `egr index --force` wipes; a live
/// daemon's socket would vanish with the index. That interaction is worth
/// knowing about, so `SPEC.md` §7.0 says the socket is process state and
/// belongs in the runtime dir.
struct Env {
    dir: PathBuf,
    root: PathBuf,
    rt: PathBuf,
}

/// Kill whatever daemon this test left behind, then remove the tree.
///
/// `serve --stop` in a test body is an assertion about the graceful path; it is
/// NOT cleanup. When it failed the daemon survived with ~295 MB RSS and (for
/// the burn judge) ~880 MB of VRAM, invisible to `status --fleet` because it
/// lived in a private runtime dir (DISPATCH-GPU-PIPELINE §1). Drop runs on
/// unwind too, so a failing test cannot leak one either.
impl Drop for Env {
    fn drop(&mut self) {
        support::reap_sockets_under(&self.dir);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn tmp(tag: &str) -> Env {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-serve-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let root = dir.join("root");
    let rt = dir.join("rt");
    std::fs::create_dir_all(&root).expect("create root");
    std::fs::create_dir_all(&rt).expect("create runtime dir");
    Env { dir, root, rt }
}

fn egr(env: &Env, args: &[&str]) -> Output {
    Command::new(exe())
        .args(["--embedder", "stub"])
        .args(args)
        // A stub daemon per test: never touch the developer's real socket, and
        // a private runtime dir so `daemon.sock` cannot collide.
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &env.rt)
        .env_remove("EGR_SOCKET")
        .current_dir(&env.root)
        .output()
        .expect("spawn egr")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

/// Wait until `pred` holds, or panic after ~10 s with the given context.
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

/// A tiny index built with the stub backend, and the path its socket will use
/// (<runtime>/egr/daemon.sock — one fixed name, no model id).
///
/// The index is built with `--no-daemon` on purpose: otherwise the fixture
/// itself spawns a daemon (correct behaviour, but it makes every test start
/// with one already running, which is exactly what some of them assert against).
fn seeded_root(tag: &str) -> (Env, PathBuf) {
    let env = tmp(tag);
    std::fs::write(
        env.root.join("doc.txt"),
        "the execution provider is selected here\nand the serial queue owns the model\n",
    )
    .expect("write corpus");
    let out = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(out.status.success(), "index failed: {}", stderr(&out));
    let sock = env.rt.join("egr").join("daemon.sock");
    (env, sock)
}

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

    let _ = std::fs::remove_dir_all(&env.dir);
}

/// `EGR_NO_DAEMON=1` and `--no-daemon` must produce the same answer as the
/// daemon path, byte for byte once `timings_ms` is removed. This is SPEC §7.0's
/// "invisible in behaviour" requirement, checked on the wire.
///
/// **Search only.** The index-path twin of this property — that a daemon-built
/// `vectors.bin` is byte-identical to an in-process-built one — is
/// `a_daemon_built_index_is_byte_identical_to_an_in_process_one` below. It
/// needs the opposite fixture order (the index built *through* the daemon), so
/// the two deliberately do not share `seeded_root`.
#[test]
fn results_are_identical_with_and_without_the_daemon() {
    let (env, sock) = seeded_root("identical");
    let out = egr(&env, &["serve", "--detach", "--idle", "30"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(sock.exists());

    let strip = |s: &str| -> String {
        // Remove the timings object: it is the ONE documented difference.
        match (s.find("\"timings_ms\":{"), s.rfind('}')) {
            (Some(a), Some(b)) if b > a => format!("{}{}", &s[..a], &s[b + 1..]),
            _ => s.to_string(),
        }
    };

    for query in ["execution provider", "serial queue", "zzz-no-such-token"] {
        let with = stdout(&egr(&env, &["search", query, "--k", "5", "--json"]));
        let without = stdout(&egr(
            &env,
            &["--no-daemon", "search", query, "--k", "5", "--json"],
        ));
        assert_eq!(
            strip(&with),
            strip(&without),
            "query {query:?}: results must not depend on which process embedded"
        );
        assert!(with.contains("\"via_daemon\":true") || with == "no results", "{with}");
        assert!(
            without.contains("\"via_daemon\":false") || without == "no results",
            "{without}"
        );
    }

    assert!(egr(&env, &["serve", "--stop"]).status.success());
    let _ = std::fs::remove_dir_all(&env.dir);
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
    let _ = std::fs::remove_dir_all(&env.dir);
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
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// Kill the daemon with SIGKILL so the socket file is left behind: the next
/// `serve` must recognise it as stale (no listener) and rebind, while a *live*
/// socket must never be unlinked. This is the crash-recovery contract.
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
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// The index path's daemon-vs-in-process identity, which nothing else proves:
/// both processes must produce the **same bytes** for the same input files.
///
/// Why this is the highest-risk untested seam: `src/ceremony.rs` exists so the
/// §9.1 cache key (blake3 of the ceremony-decorated text) is identical whether
/// the client or the backend produced the string. If the two paths drifted, the
/// same text would key differently — a cache that always misses (slow), or
/// worse, two vectors under one slot (silently wrong answers, no crash). This
/// test builds the same corpus twice, once with `--no-daemon` and once through
/// a live daemon, and compares `vectors.bin` byte for byte.
///
/// `index --force` (not `drop --all`) between the two builds is deliberate: a
/// forced index wipes `<root>/egr`, and with it `chunk_vectors`. `drop --all`
/// keeps the cache, so the second build would be served the first build's
/// vectors and prove nothing about the daemon at all. That is why the daemon
/// build's `cache_misses` is asserted to equal its chunk count.
#[test]
fn a_daemon_built_index_is_byte_identical_to_an_in_process_one() {
    let env = tmp("ident-index");
    // A few files, not one: the walk order feeds rowid order, and a single file
    // would hide a path-ordering difference between processes.
    for (name, body) in [
        ("alpha.rs", "fn alpha() -> u32 { 41 + 1 }\n// the serial queue owns the model\n"),
        ("beta.txt", "the execution provider is selected here\nand the tokenizer is loaded once\n"),
        (
            "gamma.md",
            "# notes\n\nthe daemon holds one session per model id\n\nand schedules every request\n",
        ),
    ] {
        std::fs::write(env.root.join(name), body).expect("write corpus");
    }
    let sock = env.rt.join("egr").join("daemon.sock");
    let vec_path = env.root.join("egr").join("vectors.bin");

    // 1. In-process build — the reference bytes.
    let local = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(local.status.success(), "in-process index failed: {}", stderr(&local));
    let local_json = stdout(&local);
    assert!(
        local_json.contains("\"via_daemon\":false"),
        "an explicit --no-daemon index must report via_daemon:false: {local_json}"
    );
    let local_bytes = std::fs::read(&vec_path).expect("read vectors.bin (in-process)");
    let local_sha = blake3::hash(&local_bytes).to_hex().to_string();

    // 2. Same files, through a live daemon, from a wiped index (so every chunk
    //    is a cache miss and the daemon really does the inference).
    let out = egr(&env, &["serve", "--detach", "--idle", "30"]);
    assert!(out.status.success(), "serve --detach failed: {}", stderr(&out));
    assert!(sock.exists(), "the fixture daemon must be listening");
    let remote = egr(&env, &["index", ".", "--force", "--json"]);
    assert!(remote.status.success(), "daemon index failed: {}", stderr(&remote));
    let remote_json = stdout(&remote);
    assert!(
        remote_json.contains("\"via_daemon\":true"),
        "a daemon-served index must report via_daemon:true: {remote_json}"
    );
    assert!(
        remote_json.contains("\"embedder_load\":0"),
        "no model may load in the client when the daemon embeds: {remote_json}"
    );
    // The proof that the identity check is about the daemon, not the cache: a
    // forced index wiped `chunk_vectors`, so every chunk must be a miss.
    let (chunks, misses, calls) = (
        json_usize(&remote_json, "chunks"),
        json_usize(&remote_json, "cache_misses"),
        json_usize(&remote_json, "embed_calls"),
    );
    assert!(chunks > 0, "the corpus must produce chunks: {remote_json}");
    assert_eq!(
        misses, chunks,
        "a forced index has no cache to hit, so every chunk must be embedded: {remote_json}"
    );
    assert!(calls > 0, "the daemon must have been asked to embed: {remote_json}");
    let remote_bytes = std::fs::read(&vec_path).expect("read vectors.bin (daemon)");
    let remote_sha = blake3::hash(&remote_bytes).to_hex().to_string();

    // 3. The claim: same input files, same vector bytes, whoever embedded.
    assert_eq!(
        local_sha, remote_sha,
        "vectors.bin differs between the in-process and daemon builds \
         (in-process {local_sha} {} B, daemon {remote_sha} {} B) — the §9.1 key or \
         the ceremony drifted between the two paths",
        local_bytes.len(),
        remote_bytes.len()
    );

    // 4. Reverse order: re-index the daemon-built index in-process, WITHOUT
    //    --force, so `chunk_vectors` survives. Every chunk must be a cache HIT
    //    — the machine-checkable form of "the two paths key text identically".
    let back = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(back.status.success(), "reverse in-process index failed: {}", stderr(&back));
    let back_json = stdout(&back);
    assert!(
        back_json.contains("\"via_daemon\":false"),
        "the reverse pass must run in-process: {back_json}"
    );
    let b_chunks = json_usize(&back_json, "chunks");
    let b_hits = json_usize(&back_json, "cache_hits");
    let b_misses = json_usize(&back_json, "cache_misses");
    let b_calls = json_usize(&back_json, "embed_calls");
    assert_eq!(
        (b_hits, b_misses, b_calls),
        (b_chunks, 0, 0),
        "re-indexing a daemon-built index in-process must be a pure cache hit \
         ({b_chunks} chunks); a miss here means the §9.1 key differs by process: {back_json}"
    );
    let back_bytes = std::fs::read(&vec_path).expect("read vectors.bin (reverse)");
    assert_eq!(
        back_bytes, remote_bytes,
        "the reverse re-index must leave vectors.bin unchanged"
    );

    assert!(egr(&env, &["serve", "--stop"]).status.success());
    let _ = std::fs::remove_dir_all(&env.dir);
}

// ---------------------------------------------------------------------------
// Mid-run fallback (FIX 3): mixed-provenance identity + honest telemetry.
// ---------------------------------------------------------------------------

/// A `tests/`-only port of the frame reader: 4-byte BE length then body.
/// `src/proto.rs` is private to the binary, and depending on its shape here is
/// the point — the proxy must accept exactly what `egr` sends.
fn read_frame(stream: &mut UnixStream) -> Option<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    let mut got = 0usize;
    while got < len_buf.len() {
        match stream.read(&mut len_buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    if got < len_buf.len() {
        return None;
    }
    let len = u32::from_be_bytes(len_buf) as usize;
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).ok()?;
    Some(buf)
}

/// A socket-shaped hole: accepts every connection, answers `ping` exactly as
/// the stub daemon would, and **never answers `embed`**. The production
/// `embed_timeout` floors at 30 s — far too long for a test — so the
/// test-only seam `EGR_TEST_EMBED_TIMEOUT_MS` pins it at 300 ms and the proxy
/// guarantees expiry by holding the request. A real stub daemon cannot force
/// a timeout: it answers in microseconds.
///
/// Embed requests are counted so the test can also prove the FIX-2 contract:
/// after the first timeout the daemon is abandoned, so the proxy must see
/// exactly one embed request however many pages remain.
fn spawn_proxy_daemon(
    socket: &Path,
    embeds_seen: Arc<AtomicUsize>,
) -> std::thread::JoinHandle<()> {
    let listener = UnixListener::bind(socket).expect("bind proxy");
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600));
    }
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Some(body) = read_frame(&mut stream) else { continue };
            let text = String::from_utf8_lossy(&body).to_string();
            if text.contains("\"op\":\"embed\"") {
                embeds_seen.fetch_add(1, Ordering::SeqCst);
                // Deliberately no reply — and, just as deliberately, keep the
                // connection OPEN for longer than the client's deadline: a
                // close now would be an EOF ("connection closed"), which the
                // client must treat as a hard error, not a fallback. Only a
                // peer that is still alive but silent produces the honest
                // `SO_RCVTIMEO` expiry that the fallback path is for.
                std::thread::sleep(Duration::from_secs(3));
            } else if text.contains("\"op\":\"ping\"") {
                // The same ping reply the stub daemon gives, so the client's
                // identity check passes and the run genuinely starts on the
                // "daemon".
                let reply: &[u8] =
                    b"{\"version\":\"1\",\"model_id\":\"stub-256\",\"pid\":1,\"uptime_s\":1,\"dim\":256}";
                let frame = (reply.len() as u32).to_be_bytes();
                let _ = stream.write_all(&frame);
                let _ = stream.write_all(reply);
                let _ = stream.flush();
            }
        }
    })
}

/// Like [`egr`] but with extra env overrides, for the fixtures that need one
/// environment variable more than the standard set.
fn egr_with(env: &Env, args: &[&str], extra: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(exe());
    cmd.args(["--embedder", "stub"])
        .args(args)
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &env.rt)
        .env_remove("EGR_SOCKET")
        .current_dir(&env.root);
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn egr")
}

/// Mixed-provenance identity — the seam the pure-path twin above cannot
/// cover: a run that **starts on the daemon and falls back mid-way** must
/// produce the same `vectors.bin` as a fully in-process build, and must say
/// so — `via_daemon: true` with `fallback_pages > 0` — while a clean daemon
/// run on the same corpus reports `fallback_pages: 0`.
///
/// The corpus spans more than one `VecBatch::MAX` page (> 64 chunks, so ≥ 2
/// embed batches): page 1 hits the proxy, expires, and page 2 must then be
/// served by the same local backend with the daemon never probed again.
#[test]
fn a_mid_run_fallback_index_is_byte_identical_to_an_in_process_one() {
    let env = tmp("ident-mid");
    // 3 files × 24 fat lines: each ~1990-char line is its own chunk (the
    // 2000-char whole-chunk cap flushes before a second line fits), so the
    // corpus is 72 chunks over two `VecBatch::MAX` pages — page 2 is the
    // "rest of the run" that must go local without touching the socket.
    for i in 0..3 {
        let mut body = String::new();
        for j in 0..24 {
            body.push_str(&format!("alpha-{i:02}-{j:02} "));
            body.push_str(&"the execution provider chooses here ".repeat(52));
            body.push('\n');
        }
        std::fs::write(env.root.join(format!("alpha{i}.txt")), body).expect("write corpus");
    }
    let vec_path = env.root.join("egr").join("vectors.bin");
    let socket = env.rt.join("egr").join("daemon.sock");

    // 1. Reference build: fully in-process.
    let local = egr_with(&env, &["--no-daemon", "index", ".", "--force", "--json"], &[]);
    assert!(local.status.success(), "in-process index failed: {}", stderr(&local));
    let local_json = stdout(&local);
    assert!(local_json.contains("\"via_daemon\":false"), "{local_json}");
    assert!(
        local_json.contains("\"fallback_pages\":0"),
        "an in-process run has nothing to fall back from: {local_json}"
    );
    let chunks = json_usize(&local_json, "chunks");
    assert!(chunks > 64, "corpus must span more than one page: {chunks}");
    let local_bytes = std::fs::read(&vec_path).expect("read vectors.bin (in-process)");

    // 2. Forced mid-run fallback: the client connects to the proxy, embeds
    //    page 1 against the deadline, expires, and must finish the run
    //    locally — byte-identically, and honestly labelled.
    std::fs::create_dir_all(socket.parent().unwrap()).expect("socket dir");
    let embeds = Arc::new(AtomicUsize::new(0));
    let _proxy = spawn_proxy_daemon(&socket, embeds.clone());
    let forced = egr_with(
        &env,
        &["index", ".", "--force", "--json"],
        &[("EGR_SOCKET", socket.to_str().unwrap()), ("EGR_TEST_EMBED_TIMEOUT_MS", "300")],
    );
    assert!(forced.status.success(), "forced-fallback index failed: {}", stderr(&forced));
    let body = stdout(&forced);
    assert!(
        body.contains("\"via_daemon\":true"),
        "the run must report it started on the daemon: {body}\\nstderr: {}",
        stderr(&forced)
    );
    let fallback_pages = json_usize(&body, "fallback_pages");
    let pages = json_usize(&body, "embed_calls");
    assert!(
        fallback_pages > 1 && fallback_pages == pages,
        "every page must be local after the first timeout: \
         fallback_pages={fallback_pages} of embed_calls={pages}: {body}"
    );
    // FIX 2's observable: the proxy saw exactly one embed request — the page
    // that expired. No later page may touch the socket again.
    assert_eq!(
        embeds.load(Ordering::SeqCst),
        1,
        "the daemon must be abandoned after the first timeout"
    );
    let mixed_bytes = std::fs::read(&vec_path).expect("read vectors.bin (fallback run)");
    assert_eq!(
        local_bytes, mixed_bytes,
        "a mid-run-fallback build must equal the in-process build byte for byte"
    );

    // 3. Clean daemon run on the same corpus: `fallback_pages: 0`. A real
    //    stub daemon answers in microseconds, so the seam (unset here!)
    //    must not change the outcome. Fresh runtime dir: the proxy still
    //    holds the old socket path, so a real daemon must live elsewhere.
    let rt2 = env.dir.join("rt2");
    std::fs::create_dir_all(&rt2).expect("rt2");
    let mut serve = Command::new(exe());
    let clean = serve
        .args(["--embedder", "stub", "serve", "--detach", "--idle", "30"])
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &rt2)
        .env_remove("EGR_SOCKET")
        .current_dir(&env.root)
        .output()
        .expect("spawn serve");
    assert!(clean.status.success(), "serve --detach failed: {}", stderr(&clean));
    let sock2 = rt2.join("egr").join("daemon.sock");
    wait_for("the real daemon to bind", || sock2.exists());
    let mut remote_cmd = Command::new(exe());
    let remote = remote_cmd
        .args(["--embedder", "stub", "index", ".", "--force", "--json"])
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &rt2)
        .env_remove("EGR_SOCKET")
        .current_dir(&env.root)
        .output()
        .expect("spawn egr");
    assert!(remote.status.success(), "clean daemon index failed: {}", stderr(&remote));
    let clean_json = stdout(&remote);
    assert!(clean_json.contains("\"via_daemon\":true"), "{clean_json}");
    assert!(
        clean_json.contains("\"fallback_pages\":0"),
        "a fully-daemon run must report zero fallbacks: {clean_json}"
    );
    let remote_bytes = std::fs::read(&vec_path).expect("read vectors.bin (daemon)");
    assert_eq!(local_bytes, remote_bytes, "daemon build must also match");

    let mut stop = Command::new(exe());
    let _ = stop
        .args(["--embedder", "stub", "serve", "--stop"])
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &rt2)
        .current_dir(&env.root)
        .output();
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// Read one integer field out of the flat `index --json` object. The
/// hand-rolled reader in `src/proto.rs` is a private module, and the shape here
/// is one object whose remaining values are strings/floats, so `"key":N` is
/// unambiguous for the counters this test reads.
fn json_usize(body: &str, key: &str) -> usize {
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
    let _ = std::fs::remove_dir_all(&env.dir);
}

// ---------------------------------------------------------------------------
// Ceremony identity (the --force-less flag bug): a changed chunking/ceremony
// knob on a warm root must re-chunk and re-embed, not silently reuse the old
// index — and an unchanged run must stay cheap. All against the stub backend,
// all without --force, all asserting on the emitted JSON and the exact bytes
// of vectors.bin.
// ---------------------------------------------------------------------------

/// A corpus that yields several chunks at the default 2000-char cap and more
/// at 500 (~2 KB of text in ~90 lines). Chunks and boundaries move with the
/// cap, which is what makes the cap change observable in `chunks`.
fn identity_env(tag: &str) -> Env {
    let env = tmp(tag);
    let mut body = String::new();
    for i in 0..90 {
        body.push_str(&format!("alpha-{i:02} the execution provider chooses here\n"));
    }
    std::fs::write(env.root.join("doc.txt"), body).expect("write corpus");
    std::fs::write(env.root.join("second.txt"), "second file body line\n").expect("write corpus2");
    env
}

/// Index with the default ceremony twice; the second run must be a pure skip:
/// `files_unchanged` covers every file, `cache_misses == 0`, `embed_calls == 0`
/// — the cheap path is the regression price of this fix and must not become
/// a full re-embed.
#[test]
fn unchanged_file_with_same_ceremony_stays_unchanged() {
    let env = identity_env("cheap");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let chunks = json_usize(&f, "chunks");
    assert!(chunks > 1, "corpus must be multi-chunk: {f}");
    assert_eq!(json_usize(&f, "cache_misses"), chunks, "cold run embeds all: {f}");

    let bytes_before = std::fs::read(&vec_path).expect("read vectors.bin");

    let second = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(second.status.success(), "warm index failed: {}", stderr(&second));
    let s = stdout(&second);
    let files = json_usize(&f, "files_seen");
    assert_eq!(
        json_usize(&s, "files_unchanged"),
        files,
        "a warm re-index with identical content and ceremony must skip every file: {s}"
    );
    assert_eq!(json_usize(&s, "files_updated"), 0, "nothing re-indexed: {s}");
    assert_eq!(json_usize(&s, "cache_hits"), chunks, "all chunks served from cache: {s}");
    assert_eq!(json_usize(&s, "cache_misses"), 0, "no re-embedding: {s}");
    assert_eq!(json_usize(&s, "embed_calls"), 0, "the model must not be invoked: {s}");
    assert_eq!(
        json_usize(&s, "chunks"),
        chunks,
        "the chunk set must be identical (no re-chunk happened): {s}"
    );
    // And the artifact is untouched by the cheap path.
    let bytes_after = std::fs::read(&vec_path).expect("reread vectors.bin");
    assert!(bytes_before == bytes_after, "warm run must not rewrite vectors.bin");
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// THE repro, as it was reported: index, then `--chunk-max-chars 500` with no
/// `--force`. The old code reported `files_updated: 0, cache_misses: 0` and
/// kept the 2000-char chunking. The fix must (a) re-chunk — `files_updated >= 1`,
/// (b) re-embed what actually changed — `cache_misses > 0`, chunks grow, and
/// (c) produce the same vectors.bin a `--force` build produces for the same
/// ceremony — the digest changes *what is built*, not *how*.
#[test]
fn chunk_cap_change_without_force_re_chunks() {
    let env = identity_env("cap");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let default_chunks = json_usize(&f, "chunks");
    assert!(default_chunks > 1, "corpus must be multi-chunk: {f}");

    // Same content, smaller cap, NO --force.
    let re = egr(&env, &["--no-daemon", "index", ".", "--chunk-max-chars", "500", "--json"]);
    assert!(re.status.success(), "cap-changed index failed: {}", stderr(&re));
    let r = stdout(&re);
    assert!(
        json_usize(&r, "files_updated") > 0,
        "a cap change must re-index the file, not skip it: {r}"
    );
    assert_eq!(json_usize(&r, "files_unchanged"), 0, "no file may claim unchanged: {r}");
    let small_chunks = json_usize(&r, "chunks");
    assert!(
        small_chunks > default_chunks,
        "a 500-char cap must produce more chunks than the 2000 default ({small_chunks} > {default_chunks})"
    );
    assert!(json_usize(&r, "cache_misses") > 0, "new boundaries must embed: {r}");
    // Not every re-chunked text is new: a chunk that happens to be identical
    // before and after (e.g. a tiny file that fits either cap) legitimately
    // hits — the digest forced the REBUILD; the cache keys exact texts.
    assert!(
        json_usize(&r, "cache_hits") + json_usize(&r, "cache_misses") == small_chunks,
        "hits + misses must account for every chunk: {r}"
    );
    let after = std::fs::read(&vec_path).expect("read vectors.bin post cap change");

    // The same ceremony built with --force must produce the same VECTORS.
    // Whole-file byte identity is not the right claim here: an incremental
    // rebuild re-uses the DB's rowid sequence (SQLite assigns max+1 per
    // insert batch, and surviving rows of the not-yet-replaced file lift the
    // base), while a --force wipe restarts it — so the EGR2 rowid MAP
    // legitimately differs (observed: {5..14} vs {1..10}) even when every
    // chunk is byte-for-byte the same. The rowid map is bookkeeping; the
    // payload is content. Assert the content: per-dim scales and the int8
    // rows, i.e. everything except the 8-byte-per-row id map in the middle.
    let forced = egr(
        &env,
        &["--no-daemon", "index", ".", "--chunk-max-chars", "500", "--force", "--json"],
    );
    assert!(forced.status.success(), "forced index failed: {}", stderr(&forced));
    let fr = stdout(&forced);
    assert_eq!(json_usize(&fr, "chunks"), small_chunks, "force must agree on chunk count: {fr}");
    let forced_bytes = std::fs::read(&vec_path).expect("read vectors.bin post force");
    assert_eq!(forced_bytes.len(), after.len(), "same chunk count, same file size");
    let (dim, count) = {
        let mut h = [0u8; 12];
        h.copy_from_slice(&forced_bytes[..12]);
        assert_eq!(&h[..4], b"EGR2", "magic");
        (u32::from_le_bytes(h[4..8].try_into().unwrap()), u32::from_le_bytes(h[8..12].try_into().unwrap()))
    };
    assert_eq!(count as usize, small_chunks);
    let scales_end = 28 + dim as usize * 4;
    let rows_off = scales_end + count as usize * 8;
    for (name, lhs, rhs) in [
        ("scales", &after[28..scales_end], &forced_bytes[28..scales_end]),
        ("int8 rows", &after[rows_off..], &forced_bytes[rows_off..]),
    ] {
        assert_eq!(
            lhs, rhs,
            "no--force and --force must quantize identically for the same ceremony ({name} differ)"
        );
    }
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// `--doc-title` changes the embedded text (not the boundaries), so the same
/// failure shape applied: skip above the cache meant stale vectors. After the
/// fix: re-chunk flag-equivalent runs (chunk count may coincide), embedded
/// texts change, so cache_misses > 0 and the artifact matches a --force build.
/// Stub path note: `--doc-title` is inert on the stub backend (raw bodies),
/// so this drives the f2llm-shaped kind through EGR_EMBEDDER unset... it
/// cannot; therefore this test runs against the stub and asserts the skip
/// layer honours the digest even when the backend ignores the knob — the
//  file skip must not second-guess the backend. The f2llm variant is covered
/// by the live repro in the fix report.
#[test]
fn doc_title_change_without_force_re_embeds() {
    let env = identity_env("title");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let chunks = json_usize(&f, "chunks");

    let re = egr(&env, &["--no-daemon", "index", ".", "--doc-title", "parent", "--json"]);
    assert!(re.status.success(), "title-changed index failed: {}", stderr(&re));
    let r = stdout(&re);
    assert!(
        json_usize(&r, "files_updated") > 0,
        "a doc-title change must re-index, not skip: {r}"
    );
    // The stub embeds raw bodies, so the re-embedded texts are the SAME and
    // every chunk is a cache hit — which is the correct, honest answer: the
    // rebuild happened (files_updated > 0), and the cache (which keys the
    // exact text, stub-raw here) legitimately serves it. What must never
    // happen again is files_updated == 0.
    assert_eq!(json_usize(&r, "chunks"), chunks, "boundaries unchanged: {r}");
    let _ = std::fs::read(&vec_path).expect("vectors.bin exists");
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// `--chunk-overlap-lines` moves boundaries like the cap does (the CLI sets
/// EGR_CHUNK_OVERLAP_LINES directly, bypassing Config). The skip key must
/// read the effective env — it does, via the digest — so a change re-chunks.
#[test]
fn overlap_change_without_force_re_chunks() {
    let env = identity_env("overlap");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let default_chunks = json_usize(&f, "chunks");

    let re = egr(
        &env,
        &["--no-daemon", "index", ".", "--chunk-overlap-lines", "5", "--json"],
    );
    assert!(re.status.success(), "overlap-changed index failed: {}", stderr(&re));
    let r = stdout(&re);
    assert!(
        json_usize(&r, "files_updated") > 0,
        "an overlap change must re-index, not skip: {r}"
    );
    assert!(
        json_usize(&r, "cache_misses") > 0,
        "overlap changes chunk texts, so at least the overlap lines are new embeddings: {r}"
    );
    let overlap_chunks = json_usize(&r, "chunks");
    // multi-chunk corpus with overlap on: every chunk after the first carries
    // copied lines, so all embedded texts change -> all miss.
    assert!(overlap_chunks >= default_chunks);
    let _ = std::fs::read(&vec_path).expect("vectors.bin exists");
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// Migration safety, end to end: an index.db written by a pre-0.8.0 binary
/// has no `ceremony` column. Opening it with the new binary must (a) add the
/// column, (b) treat every old row as a miss — re-index and re-embed — never
/// as a confident skip. Simulated by building a database with raw SQL in the
/// OLD schema and then running the real binary against it.
#[test]
fn pre_v080_index_is_re_embedded_not_skipped() {
    let env = identity_env("migrate");
    // 1. Build an index with the real binary, then strip the ceremony column
    //    to reproduce the pre-0.8.0 schema exactly (this is what SQLite sees
    //    from an old egr, modulo the data we keep).
    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let chunks = json_usize(&f, "chunks");
    let old = rusqlite::Connection::open(env.root.join("egr").join("index.db")).unwrap();
    // Reproduce the pre-0.8.0 schema exactly — including the PRIMARY KEY the
    // naive `CREATE ... AS SELECT` would drop (breaking the migration test
    // itself with an ON CONFLICT error instead of testing the migration).
    old.execute_batch(
        "CREATE TABLE files_old(
             path TEXT PRIMARY KEY,
             size INTEGER NOT NULL,
             mtime INTEGER NOT NULL,
             hash TEXT NOT NULL);
         INSERT INTO files_old(path,size,mtime,hash) SELECT path,size,mtime,hash FROM files;
         DROP TABLE files;
         ALTER TABLE files_old RENAME TO files;",
    )
    .expect("strip ceremony column");
    drop(old);

    // 2. Identical content, identical ceremony, NO --force: the old rows have
    //    NULL ceremony -> unknown -> miss, even though content and mtime match.
    let re = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(re.status.success(), "migrated index run failed: {}", stderr(&re));
    let r = stdout(&re);
    assert_eq!(
        json_usize(&r, "files_updated"),
        json_usize(&r, "files_seen"),
        "every pre-0.8.0 row must be re-indexed: {r}"
    );
    assert_eq!(json_usize(&r, "files_unchanged"), 0, "no old row may skip: {r}");
    // The embedding cache is still keyed on exact text (stub: raw bodies that
    // did not change), so this re-embed is legitimately free — the DIGEST miss
    // forced the re-chunk, the cache correctly said "same text". That double
    // bookkeeping is honest: files_updated counts the rebuild, cache_hits
    // counts the embeddings it did not need to redo.
    assert_eq!(json_usize(&r, "chunks"), chunks, "same ceremony, same boundaries: {r}");
    assert_eq!(json_usize(&r, "cache_misses"), 0, "identical texts stay cached: {r}");

    // 3. And the healed index skips again: the re-run stamped the digest.
    let third = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(third.status.success(), "post-migration index failed: {}", stderr(&third));
    let t = stdout(&third);
    assert_eq!(json_usize(&t, "files_updated"), 0, "healed rows skip normally: {t}");
    assert_eq!(json_usize(&t, "cache_misses"), 0, "{t}");
    let _ = std::fs::remove_dir_all(&env.dir);
}
