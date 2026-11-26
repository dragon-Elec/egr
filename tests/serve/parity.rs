//! Index-vs-daemon parity: the same work must produce the same bytes whichever
//! process embedded, including a run that starts on a daemon and falls back
//! mid-way. Search parity and both index shapes live here because they are one
//! property: the §9.1 key and the ceremony must not depend on the process.

use std::io::{Read as _, Write as _};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::support::{Sandbox, egr, egr_with, json_usize, seeded_root, stderr, stdout, wait_for};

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
    let env = Sandbox::new("ident-index");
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
    let env = Sandbox::new("ident-mid");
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
    let mut serve = env.cmd();
    let clean = serve
        .args(["--embedder", "stub", "serve", "--detach", "--idle", "30"])
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &rt2)
        .env("EGR_SOCKET", rt2.join("egr").join("daemon.sock"))
        .output()
        .expect("spawn serve");
    assert!(clean.status.success(), "serve --detach failed: {}", stderr(&clean));
    let sock2 = rt2.join("egr").join("daemon.sock");
    wait_for("the real daemon to bind", || sock2.exists());
    let mut remote_cmd = env.cmd();
    let remote = remote_cmd
        .args(["--embedder", "stub", "index", ".", "--force", "--json"])
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &rt2)
        .env("EGR_SOCKET", &sock2)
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

    let mut stop = env.cmd();
    let _ = stop
        .args(["--embedder", "stub", "serve", "--stop"])
        .env("EGR_EMBEDDER", "stub")
        .env("XDG_RUNTIME_DIR", &rt2)
        .env("EGR_SOCKET", &sock2)
        .output();
}
