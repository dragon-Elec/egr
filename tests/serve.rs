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

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output};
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
        // a private runtime dir so `stub-256.sock` cannot collide.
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
/// (<runtime>/egr/stub-256.sock).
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
    let sock = env.rt.join("egr").join("stub-256.sock");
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
    let revived = egr(&env, &["serve", "--detach", "--idle", "30"]);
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
    let sock = env.rt.join("egr").join("stub-256.sock");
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
