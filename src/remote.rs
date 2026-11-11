//! Client side of `egr serve` (SPEC §7.0): find or spawn the daemon and use it
//! as an `Embedder`.
//!
//! **Why an `Embedder` and not a special path.** `search` and `index` already
//! drive everything through the trait (`embed_batch`, `chunk_input`,
//! `query_input`). A daemon-backed implementation of the same trait means the
//! fallback is not a second code path — the only difference is where the
//! floats came from, which is exactly the "invisible in behaviour" requirement.
//! The ceremony is applied *client-side* by `ceremony.rs`, so the §9.1 cache key
//! (blake3 of the embedded string) is identical on both paths; a daemon that
//! decorated text itself would silently miss that cache on every run.
//!
//! **Identity without loading.** To name the socket and open the store the
//! client needs `(model_id, dim)` — the same string the daemon will load. Both
//! come from artifact metadata: `stub` is fixed, `f2llm` uses the cached
//! `.egr-identity` file (SPEC §5.5), and `gemma` hashes its two load-bearing
//! files through the same cache. The numbers are a *routing hint*: the daemon
//! still runs the authoritative `verify_artifacts` + identity before any
//! session, and every connection is validated by a `ping` whose `model_id`
//! must match. A stale hint therefore means "fall back in-process", never
//! "use a different model".

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::ceremony::{Ceremony, Kind};
use crate::embedder::{self, Embedder, STUB_DIM};
use crate::proto::{self, EmbedKind, Request, Response};

/// How long a client waits for one embed round trip. Inflation is the
/// daemon's job and a cold daemon has already loaded its model, so this is a
/// liveness bound, not a performance target. Exceeding it means the daemon is
/// stuck — the caller falls back in-process rather than hanging.
const EMBED_TIMEOUT: Duration = Duration::from_secs(30);

/// How long `--detach` and auto-spawn wait for the socket to answer `ping`.
/// A cold daemon pays the ~578 ms model load (SPEC §2.1) before it can answer,
/// so 5 s is ~8× the measured cost and still bounded.
const READY_TIMEOUT: Duration = Duration::from_secs(5);

/// The idle window a spawned daemon uses. `--idle` on an explicit `serve` wins;
/// this is only the auto-spawn default from SPEC §7.0.
pub(crate) const SPAWN_IDLE_S: u64 = 300;

/// `(model_id, dim)` for the backend this process would load, resolved WITHOUT
/// loading it.
pub(crate) fn identity() -> Result<(String, u32)> {
    let f2 = embedder::f2llm_dir();
    let f2_ready = f2.join("model_int8.onnx").is_file() && f2.join("tokenizer.json").is_file();
    let gemma = embedder::model_dir();
    let gemma_ready = gemma.join("model_quantized.onnx").is_file()
        && gemma.join("model_quantized.onnx_data").is_file()
        && gemma.join("tokenizer.json").is_file();

    let chosen = match std::env::var("EGR_EMBEDDER").as_deref() {
        Ok("stub") => Kind::Stub,
        Ok("f2llm") => Kind::F2llm,
        Ok("gemma") => Kind::Gemma,
        Ok(other) => anyhow::bail!(
            "EGR_EMBEDDER must be 'stub', 'gemma' or 'f2llm', got '{other}'"
        ),
        // Same auto order as `build_embedder` (SPEC §5): f2llm, then gemma,
        // then stub. A client that disagreed here would name the wrong socket.
        Err(_) => {
            if f2_ready {
                Kind::F2llm
            } else if gemma_ready {
                Kind::Gemma
            } else {
                Kind::Stub
            }
        }
    };
    match chosen {
        Kind::Stub => Ok((format!("stub-{STUB_DIM}"), STUB_DIM)),
        Kind::F2llm => {
            anyhow::ensure!(
                f2_ready,
                "F2LLM artifacts are missing from {} — cannot identify the daemon's model",
                f2.display()
            );
            let id = embedder::model_id_for(&f2, &f2.join("model_int8.onnx"))?;
            Ok((id, crate::f2llm::F2LLM_DIM as u32))
        }
        Kind::Gemma => {
            anyhow::ensure!(
                gemma_ready,
                "gemma artifacts are missing from {} — cannot identify the daemon's model",
                gemma.display()
            );
            // Same components `verify_artifacts` hashes for identity: the
            // weights blob and the tokenizer (SPEC §5.5). Through
            // `cached_identity` so the second invocation is a stat, not a
            // 313 MB read. The daemon re-derives this authoritatively before
            // its first session, so a stale cache costs a fallback, not a
            // wrong answer.
            let w = embedder::cached_identity(&gemma.join("model_quantized.onnx_data"))?;
            let t = embedder::cached_identity(&gemma.join("tokenizer.json"))?;
            // Mirrors the 128/256/512/768 gate in `GemmaEmbedder::open_in_timed`;
            // an invalid value is an error on both paths, and a disagreement
            // is caught by the ping's dim comparison.
            let dim = match std::env::var("EGR_MRL_DIM") {
                Ok(v) => v.parse::<u32>().unwrap_or(256),
                Err(_) => 256,
            };
            Ok((format!("gemma-2-q8:{}:{}", &w[..16], &t[..16]), dim))
        }
    }
}

/// A connected daemon, dressed as an `Embedder`.
pub(crate) struct RemoteEmbedder {
    socket: PathBuf,
    model_id: String,
    dim: u32,
    ceremony: Ceremony,
    /// Milliseconds spent inside socket round trips. Reported as
    /// `timings_ms.daemon` (SPEC §7.2) — the number that says the work left
    /// this process.
    socket_ms: AtomicU64,
    /// Texts sent. Used by tests and by the failure message; cheap.
    sent: AtomicU64,
}

impl RemoteEmbedder {
    /// Connect to `socket` and prove it serves `model_id` at `dim`. A ping
    /// failure or a disagreement is an error, which the caller turns into the
    /// documented in-process fallback.
    pub(crate) fn connect(socket: &Path, model_id: &str, dim: u32) -> Result<Self> {
        let mut stream = std::os::unix::net::UnixStream::connect(socket)
            .with_context(|| format!("connect {}", socket.display()))?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let body = proto::encode_request(&Request::Ping);
        proto::write_frame(&mut stream, body.as_bytes())?;
        let reply = proto::read_frame(&mut stream)?;
        match proto::decode_response(&reply)? {
            Response::Ping {
                model_id: theirs,
                dim: their_dim,
                ..
            } => {
                anyhow::ensure!(
                    theirs == model_id,
                    "socket {} serves model '{theirs}', not '{model_id}'",
                    socket.display()
                );
                anyhow::ensure!(
                    their_dim == dim,
                    "socket {} serves dim {their_dim}, expected {dim}",
                    socket.display()
                );
            }
            Response::Error { message, hint } => {
                anyhow::bail!("daemon refused the connection check: {message} — {hint}")
            }
            other => anyhow::bail!("unexpected ping reply: {other:?}"),
        }
        Ok(Self {
            socket: socket.to_path_buf(),
            model_id: model_id.to_string(),
            dim,
            ceremony: Ceremony::from_env(kind_of(model_id)),
            socket_ms: AtomicU64::new(0),
            sent: AtomicU64::new(0),
        })
    }

    /// Socket round-trip time accumulated over this invocation, in ms.
    pub(crate) fn socket_ms(&self) -> u64 {
        self.socket_ms.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn texts_sent(&self) -> u64 {
        self.sent.load(Ordering::Relaxed)
    }

    pub(crate) fn socket_path(&self) -> &Path {
        &self.socket
    }

    fn round_trip(&self, req: &Request) -> Result<Response> {
        let t = std::time::Instant::now();
        let mut stream = std::os::unix::net::UnixStream::connect(&self.socket)
            .with_context(|| format!("connect {}", self.socket.display()))?;
        stream.set_read_timeout(Some(EMBED_TIMEOUT))?;
        stream.set_write_timeout(Some(EMBED_TIMEOUT))?;
        let body = proto::encode_request(req);
        proto::write_frame(&mut stream, body.as_bytes())?;
        let reply = proto::read_frame(&mut stream)?;
        let resp = proto::decode_response(&reply)?;
        self.socket_ms
            .fetch_add(t.elapsed().as_millis() as u64, Ordering::Relaxed);
        Ok(resp)
    }
}

/// Which ceremony template a `model_id` belongs to. The id is the registry's
/// own string (`stub-256`, `f2llm-80m-q8:…`, `gemma-2-q8:…`), so this reads
/// the prefix rather than guessing from flags.
fn kind_of(model_id: &str) -> Kind {
    if model_id.starts_with("f2llm") {
        Kind::F2llm
    } else if model_id.starts_with("gemma") {
        Kind::Gemma
    } else {
        Kind::Stub
    }
}

impl Embedder for RemoteEmbedder {
    fn dim(&self) -> u32 {
        self.dim
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        // Client-side ceremony: identical to the in-process backend's, so the
        // §9.1 cache key (blake3 of this exact string) matches either way.
        self.ceremony.document(path, body)
    }
    fn query_input(&self, query: &str) -> String {
        self.ceremony.query(query)
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // `kind` travels for validation/diagnostics only; the ceremony is
        // already in `texts` (see the module docs).
        let kind = if self.ceremony_is_query(texts) {
            EmbedKind::Query
        } else {
            EmbedKind::Document
        };
        self.sent
            .fetch_add(texts.len() as u64, Ordering::Relaxed);
        match self.round_trip(&Request::Embed {
            texts: texts.to_vec(),
            kind,
            model_id: Some(self.model_id.clone()),
        })? {
            Response::Embed { vectors, dim } => {
                anyhow::ensure!(
                    dim == self.dim,
                    "daemon answered dim {dim}, expected {}",
                    self.dim
                );
                anyhow::ensure!(
                    vectors.len() == texts.len(),
                    "daemon answered {} vectors for {} texts",
                    vectors.len(),
                    texts.len()
                );
                for (i, v) in vectors.iter().enumerate() {
                    anyhow::ensure!(
                        v.len() == self.dim as usize,
                        "vector {i} has {} components, expected {}",
                        v.len(),
                        self.dim
                    );
                }
                Ok(vectors)
            }
            Response::Error { message, hint } => {
                anyhow::bail!("daemon refused the embed request: {message} — {hint}")
            }
            other => anyhow::bail!("unexpected embed reply: {other:?}"),
        }
    }
}

impl RemoteEmbedder {
    /// The only caller that embeds a single query is `cmd_search`, which always
    /// passes exactly one text produced by `query_input`. Indexing always sends
    /// documents. Distinguishing them lets the daemon log/route correctly
    /// without the client threading a `kind` argument through the trait.
    fn ceremony_is_query(&self, texts: &[String]) -> bool {
        texts.len() == 1 && self.ceremony.is_query(&texts[0])
    }
}

// ---------------------------------------------------------------------------
// Find-or-spawn
// ---------------------------------------------------------------------------

/// True when the caller asked for in-process execution.
pub(crate) fn disabled() -> bool {
    std::env::var_os("EGR_NO_DAEMON").is_some()
}

/// Resolve the socket for the resolved backend, then connect — spawning a
/// daemon if nothing answers. `Err` carries the reason; the caller logs it and
/// runs in-process.
pub(crate) fn connect_or_spawn(explicit_socket: Option<&Path>) -> Result<RemoteEmbedder> {
    let (model_id, dim) = identity().context("resolve model identity")?;
    let socket = crate::daemon::socket::resolve(&model_id, explicit_socket)?;
    match RemoteEmbedder::connect(&socket, &model_id, dim) {
        Ok(c) => return Ok(c),
        Err(e) => {
            // Log at debug-clarity level: this is the normal cold path.
            if !crate::commands::quiet() {
                eprintln!("daemon: {} — starting one", short(&e));
            }
        }
    }
    spawn(&socket, SPAWN_IDLE_S)?;
    RemoteEmbedder::connect(&socket, &model_id, dim)
        .with_context(|| format!("daemon at {} did not come up", socket.display()))
}

/// Spawn a detached `serve` on `socket` and wait (bounded) for `ping`.
pub(crate) fn spawn(socket: &Path, idle_s: u64) -> Result<()> {
    let exe = std::env::current_exe().context("resolve this binary's path for spawn")?;
    let log = crate::daemon::socket::log_path()?;
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log)
        .with_context(|| format!("open {}", log.display()))?;
    let err_file = log_file.try_clone().context("duplicate log handle")?;
    let mut child = std::process::Command::new(&exe)
        // NO `--detach` on the child: the child IS the daemon and must run in
        // the foreground. Passing `--detach` here made the child spawn a
        // child, forever — a fork bomb that only stopped when the box ran out
        // of PIDs. The detach *contract* (stdio to a log, wait for ping) is
        // implemented by this function, not by re-invoking it in the child.
        .arg("serve")
        // `--socket` makes both sides agree even if one of them computes the
        // default path differently (it cannot, but the flag removes the class).
        .arg("--socket")
        .arg(socket)
        .arg("--idle")
        .arg(idle_s.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(err_file))
        .spawn()
        .with_context(|| format!("spawn {} serve", exe.display()))?;
    match crate::daemon::server::wait_ready(socket, READY_TIMEOUT) {
        Ok(()) => Ok(()),
        Err(e) => {
            // A spawned daemon that never answered is a stray process holding a
            // socket and ~290 MB. Kill it; the caller falls back in-process.
            let killed = child.kill().is_ok();
            // Reap it so the process table does not collect a zombie for the
            // rest of this short-lived client.
            match child.wait() {
                Ok(status) => {
                    if !killed && !status.success() {
                        if !crate::commands::quiet() {
                            eprintln!("daemon: spawned process exited {status} without answering");
                        }
                    }
                }
                Err(we) => eprintln!("daemon: could not reap spawned process: {we}"),
            }
            anyhow::bail!(
                "spawned daemon (pid {}) did not answer: {e}{} (log: {})",
                child.id(),
                if killed { "; killed" } else { "; could not kill" },
                log.display()
            );
        }
    }
}

/// First line of an error chain, capped — the fallback note must stay one line
/// so a machine caller's stderr does not become prose.
fn short(e: &anyhow::Error) -> String {
    let s = format!("{e:#}");
    let first = s.lines().next().unwrap_or_default();
    let mut out: String = first.chars().take(200).collect();
    if first.chars().count() > 200 {
        out.push('…');
    }
    out
}

/// `status`'s daemon object (SPEC §7.0): `running:false` is an answer, never an
/// error, so this never returns `Err` for an absent daemon.
pub(crate) fn status_json(explicit_socket: Option<&Path>) -> String {
    let mut socket_display = String::from("null");
    let mut body =
        String::from("{\"running\":false,\"pid\":null,\"uptime_s\":null,\"rss_mb\":null");
    // Report the path even when the daemon is down: it is where one *would* be,
    // and an agent debugging "why is this slow" needs that string.
    let resolved = identity()
        .context("resolve model identity")
        .and_then(|(m, _)| crate::daemon::socket::resolve(&m, explicit_socket));
    match resolved {
        Ok(socket) => {
            socket_display = crate::commands::json_str(&socket.display().to_string());
            match query_stats(&socket) {
                Ok((pid, uptime_s, rss_mb, served)) => {
                    body = format!(
                        "{{\"running\":true,\"pid\":{pid},\"uptime_s\":{uptime_s},\
                         \"rss_mb\":{rss_mb},\"requests_served\":{served}"
                    );
                }
                // "No socket" and "socket with nobody listening" are the NORMAL
                // answers this function exists to report as `running:false`; a
                // warning on every `status` would train people to ignore it.
                // Anything else (permission denied, a malformed reply, a timeout)
                // is unexpected and is said out loud.
                Err(e) if is_absent(&e) => {}
                Err(e) => {
                    if !crate::commands::quiet() {
                        eprintln!("daemon: status probe failed ({})", short(&e));
                    }
                }
            }
        }
        Err(e) => {
            if !crate::commands::quiet() {
                eprintln!("daemon: socket path unknown ({})", short(&e));
            }
        }
    }
    body.push_str(&format!(",\"socket\":{socket_display}}}"));
    body
}

/// True when the error means "there is no daemon", not "something went wrong".
fn is_absent(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        matches!(
            c.downcast_ref::<std::io::Error>().map(|io| io.kind()),
            Some(std::io::ErrorKind::NotFound) | Some(std::io::ErrorKind::ConnectionRefused)
        )
    })
}

fn query_stats(socket: &Path) -> Result<(u32, u64, u64, u64)> {
    let mut stream = std::os::unix::net::UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    proto::write_frame(&mut stream, proto::encode_request(&Request::Stats).as_bytes())?;
    let body = proto::read_frame(&mut stream)?;
    match proto::decode_response(&body)? {
        Response::Stats {
            pid,
            uptime_s,
            rss_mb,
            requests_served,
            ..
        } => Ok((pid, uptime_s, rss_mb, requests_served)),
        Response::Error { message, .. } => anyhow::bail!("{message}"),
        other => anyhow::bail!("unexpected stats reply: {other:?}"),
    }
}

/// `serve --stop` (SPEC §7.0): ask the daemon to stop and wait for the socket
/// to go away. Not running is success with a clear message.
pub(crate) fn stop(explicit_socket: Option<&Path>) -> Result<bool> {
    let (model_id, _dim) = identity()?;
    let socket = crate::daemon::socket::resolve(&model_id, explicit_socket)?;
    let mut stream = match std::os::unix::net::UnixStream::connect(&socket) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        // A stale node (nobody listening) is not a running daemon either.
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
            eprintln!(
                "note: {} is a stale socket (no listener); removing it",
                socket.display()
            );
            match std::fs::remove_file(&socket) {
                Ok(()) => return Ok(false),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                Err(e) => {
                    return Err(e).with_context(|| format!("remove {}", socket.display()));
                }
            }
        }
        Err(e) => return Err(e).with_context(|| format!("connect {}", socket.display())),
    };
    if let Err(e) = (|| -> Result<()> {
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        proto::write_frame(&mut stream, proto::encode_request(&Request::Shutdown).as_bytes())?;
        let body = proto::read_frame(&mut stream)?;
        match proto::decode_response(&body)? {
            Response::Shutdown { ok: true } => Ok(()),
            Response::Shutdown { ok: false } => anyhow::bail!("daemon refused to stop"),
            Response::Error { message, hint } => anyhow::bail!("{message} — {hint}"),
            other => anyhow::bail!("unexpected shutdown reply: {other:?}"),
        }
    })() {
        anyhow::bail!("{} — the daemon is still running", short(&e));
    }
    // Wait for the process to actually go: the socket disappearing is the
    // observable that matters (a connect after removal cannot reach it).
    let deadline = std::time::Instant::now() + READY_TIMEOUT;
    while std::time::Instant::now() < deadline {
        if !socket.exists() {
            return Ok(true);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    anyhow::bail!(
        "daemon acknowledged shutdown but {} still exists after {}s — it will finish its \
         current call and clean up",
        socket.display(),
        READY_TIMEOUT.as_secs()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::server::{self, Bound};
    use crate::embedder::StubEmbedder;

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
            server::serve(listener, cfg, Box::new(StubEmbedder::new(STUB_DIM)))
        });

        let mut client =
            RemoteEmbedder::connect(&socket, &format!("stub-{STUB_DIM}"), STUB_DIM).unwrap();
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

        // A mismatched identity is refused by the ping check, not obeyed.
        let err = match RemoteEmbedder::connect(&socket, "stub-999", 999) {
            Ok(_) => panic!("a mismatched model must be refused"),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(msg.contains("serves model"), "{msg}");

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
            server::serve(listener, cfg, Box::new(StubEmbedder::new(STUB_DIM)))
        });
        let mut client =
            RemoteEmbedder::connect(&socket, &format!("stub-{STUB_DIM}"), STUB_DIM).unwrap();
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
        assert!(json.contains("absent.sock"), "the path is reported anyway: {json}");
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
            server::serve(listener, cfg, Box::new(StubEmbedder::new(STUB_DIM)))
        });
        let json = status_json(Some(&socket));
        assert!(json.starts_with("{\"running\":true"), "{json}");
        assert!(json.contains(&format!("\"pid\":{}", std::process::id())), "{json}");
        assert!(json.contains(&format!("\"socket\":{}", crate::commands::json_str(
            &socket.display().to_string()
        ))));
        let mut s = std::os::unix::net::UnixStream::connect(&socket).unwrap();
        proto::write_frame(&mut s, proto::encode_request(&Request::Shutdown).as_bytes()).unwrap();
        let _ = proto::read_frame(&mut s).unwrap();
        handle.join().unwrap().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `stop` on a path with no listener is `Ok(false)`, and on a stale node it
    /// removes the file so the next `serve` can bind cleanly.
    #[test]
    fn stop_is_idempotent_and_cleans_stale_nodes() {
        let _env = crate::testlock::env();
        // SAFETY: test-local.
        unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
        let dir = tmp("stop");
        let socket = dir.join("gone.sock");
        assert!(!stop(Some(&socket)).unwrap(), "nothing to stop");

        let l = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        drop(l); // leaves the node, no listener
        assert!(socket.exists());
        assert!(!stop(Some(&socket)).unwrap());
        assert!(!socket.exists(), "a stale node must be removed");
        unsafe { std::env::remove_var("EGR_EMBEDDER") };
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
            identity().unwrap(),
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
            ceremony: Ceremony::from_env(Kind::Stub),
            socket_ms: AtomicU64::new(0),
            sent: AtomicU64::new(0),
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
            ceremony: Ceremony::from_env(Kind::F2llm),
            socket_ms: AtomicU64::new(0),
            sent: AtomicU64::new(0),
        };
        let q = f2.query_input("find auth");
        assert!(f2.ceremony_is_query(&[q.clone()]));
        assert!(!f2.ceremony_is_query(&[f2.chunk_input("/x/a.rs", &q)]));
        // A failed round trip must surface as an error, not an empty vector.
        assert!(c.embed_batch(&["x".to_string()]).is_err());
        let _ = &mut c;
    }

    #[test]
    fn short_error_is_one_bounded_line() {
        let e = anyhow::anyhow!("first line\nsecond line");
        assert_eq!(short(&e), "first line");
        let long = "x".repeat(500);
        let s = short(&anyhow::anyhow!("{long}"));
        assert!(s.ends_with('…') && s.chars().count() <= 201, "{}", s.chars().count());
    }
}
