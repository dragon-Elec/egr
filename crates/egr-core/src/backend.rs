//! Backend selection for `search`/`index`: the daemon if one will serve us, the
//! in-process model otherwise (SPEC §7.0).
//!
//! **Fallback is invisible in behaviour.** Both arms implement `Embedder`, so
//! the calling code — chunking, cache keys, fusion, ranking, JSON — is one
//! code path. Only `timings_ms` and the single stderr note differ, which is the
//! requirement stated verbatim in SPEC §7.0.
//!
//! **Order of decisions:**
//!   1. `--no-daemon` / `EGR_NO_DAEMON=1` → in-process, unchanged.
//!   2. connect → ping must agree on `model_id` and `dim`.
//!   3. nothing listening → spawn `serve --detach`, wait ≤5 s, connect once.
//!   4. any failure at 2–3 → one stderr line naming the reason, in-process.
//!   5. a **round-trip deadline** on a large index page → the daemon is not
//!      broken, this page was too big for its budget. The page is embedded
//!      in-process and the run continues (see [`Backend::embed_batch`]); a
//!      timeout must never abort an index that would otherwise succeed.
//!      The first expiry also **abandons the daemon for the rest of the
//!      run**, and every locally-embedded page is counted so the mixed
//!      provenance is visible as `timings_ms.fallback_pages`.
//!
//! The reason is never swallowed: a run that silently changed *where the work
//! happened* would make every later `timings_ms` comparison unreadable.

use anyhow::Result;

use crate::embedder::{self, Embedder, LoadTimings};
use crate::remote::{self, RemoteEmbedder};

/// Which process embeds for this invocation.
pub(crate) enum Backend {
    /// The model lives in this process. `LoadTimings` is its load split.
    Local {
        emb: Box<dyn Embedder>,
        load: LoadTimings,
        /// Model load as measured around the constructor.
        load_ms: u64,
    },
    /// Vectors come from a daemon. No model was loaded here, so `load_ms` is 0
    /// by construction (SPEC §7.0) — and `daemon_ms` says what the socket cost.
    ///
    /// There is deliberately no `connect_ms` field: the connect/ping/spawn wait
    /// is not reported as a stage because on the search path it *is* part of
    /// `query_embed` (the first round trip), and reporting one window twice is
    /// exactly the conflation `timings_ms` exists to prevent. A cold auto-spawn
    /// shows up as `via_daemon=true, embedder_load=0` with a `total` above the
    /// sum of the stages — the residual, where the daemon's own load lives.
    ///
    /// `local` is the escape hatch for a page the daemon's deadline could not
    /// cover: it is built lazily, on the first timeout, and `via_daemon` stays
    /// true because it reports how this invocation *started*. Building it
    /// eagerly would pay a 578 ms load on every remote run — the exact cost the
    /// daemon exists to avoid.
    Remote {
        emb: RemoteEmbedder,
        local: Option<Box<Backend>>,
        /// Pages embedded through `local`: the page that hit the deadline and
        /// every page after it, because the daemon is abandoned for the rest
        /// of the run (see [`Backend::embed_batch`]). Reported as
        /// `timings_ms.fallback_pages` (SPEC §7.0); 0 — the always-present
        /// default — means "no page fell back", i.e. a clean daemon run.
        fallback_pages: u64,
    },
}

impl Backend {
    /// True when this run **started on the daemon** (SPEC §7.0) — not a
    /// promise that every vector came from it. After a mid-run fallback
    /// this stays true by design: existing tests and docs read it as "which
    /// arm the run began in", and the mixed state is reported separately by
    /// [`Backend::fallback_pages`], so the pair can never lie.
    pub(crate) fn via_daemon(&self) -> bool {
        matches!(self, Backend::Remote { .. })
    }

    /// Milliseconds spent on **socket round trips** for this invocation
    /// (SPEC §7.0), summed over every `embed` call made. 0 in-process, and 0
    /// for a run that connected but never embedded.
    ///
    /// Deliberately NOT the connect/ping/spawn wait: on the search path that
    /// round trip is already inside `query_embed` (it *is* the query embedding),
    /// so folding it in here would make two stages describe one window. The
    /// spawn wait a cold auto-spawn pays is in the `total` residual — and it is
    /// identifiable there, because `via_daemon=true` with `embedder_load=0`
    /// means the only thing that can fill the residual is the daemon's own load.
    ///
    /// **Call after the embedding work**: the counter accumulates.
    pub(crate) fn daemon_ms(&self) -> u64 {
        match self {
            Backend::Local { .. } => 0,
            Backend::Remote { emb, local, .. } => {
                emb.socket_ms() + local.as_ref().map_or(0, |l| l.daemon_ms())
            }
        }
    }

    /// Pages this run embedded **locally through the fallback backend** after
    /// the daemon's round-trip deadline expired on an earlier page (SPEC
    /// §7.0). 0 means every page the daemon was asked for was answered by
    /// the daemon — a clean daemon measurement. Mirrors [`Backend::daemon_ms`]:
    /// call after the embedding work, the counter accumulates.
    pub(crate) fn fallback_pages(&self) -> u64 {
        match self {
            Backend::Local { .. } => 0,
            Backend::Remote { fallback_pages, .. } => *fallback_pages,
        }
    }

    /// `embedder_load` for the telemetry: the in-process constructor cost, or
    /// **0** when the load happened in another process (SPEC §7.0 — a zero that
    /// means "not here", which is the same convention every other elided stage
    /// uses).
    pub(crate) fn load_ms(&self) -> u64 {
        match self {
            Backend::Local { load_ms, .. } => *load_ms,
            Backend::Remote { .. } => 0,
        }
    }

    /// The session/tokenizer split of the load. Zero on the remote path, by the
    /// same rule as `load_ms`.
    pub(crate) fn load(&self) -> LoadTimings {
        match self {
            Backend::Local { load, .. } => *load,
            Backend::Remote { .. } => LoadTimings::default(),
        }
    }
}

impl Embedder for Backend {
    fn dim(&self) -> u32 {
        match self {
            Backend::Local { emb, .. } => emb.dim(),
            Backend::Remote { emb, .. } => emb.dim(),
        }
    }
    fn model_id(&self) -> &str {
        match self {
            Backend::Local { emb, .. } => emb.model_id(),
            Backend::Remote { emb, .. } => emb.model_id(),
        }
    }
    fn truncated(&self) -> crate::limits::Truncated {
        // A mixed run (daemon pages, then local fallback pages) must report
        // BOTH loss counters: a fallback that came back clean does not erase
        // what the daemon cut, and vice versa. `limits::accumulate` gives the
        // one fold that keeps count right while the detail describes the most
        // recent cut.
        match self {
            Backend::Local { emb, .. } => emb.truncated(),
            Backend::Remote { emb, local, .. } => {
                let mut total = emb.truncated();
                if let Some(l) = local {
                    crate::limits::accumulate(&mut total, l.truncated());
                }
                total
            }
        }
    }
    fn model_name(&self) -> &'static str {
        match self {
            Backend::Local { emb, .. } => emb.model_name(),
            Backend::Remote { emb, .. } => emb.model_name(),
        }
    }
    fn via_daemon(&self) -> bool {
        // `Backend::via_daemon` (inherent) is the same predicate and stays the
        // telemetry definition; the trait method is what a REFUSAL message
        // needs, because `limits::enforce` sees the embedder, not the enum.
        Backend::via_daemon(self)
    }
    fn daemon_ms(&self) -> u64 {
        Backend::daemon_ms(self)
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self {
            Backend::Local { emb, .. } => emb.embed_batch(texts),
            Backend::Remote {
                emb,
                local,
                fallback_pages,
            } => {
                // After the first fallback the daemon is abandoned for the
                // rest of the run: never probed again, never waited on again.
                // The deadline is already payload-derived and generous — 4×
                // margin over the measured 1,935 tok/s (SPEC §5.4) — so a
                // *second* expiry on the next page can only mean the daemon
                // is not keeping up on this machine, and re-probing it would
                // pay a full deadline (up to ~139 s per page on the stated
                // 2-core DDR3 target) to save at most one round trip. A
                // transient stall would have recovered inside the first,
                // already-generous deadline. Every page served here is
                // counted so `fallback_pages` reports what an agent actually
                // wants to know: all pages after the switch were local.
                if let Some(l) = local.as_mut() {
                    *fallback_pages += 1;
                    return l.embed_batch(texts);
                }
                match emb.embed_batch(texts) {
                    Ok(v) => Ok(v),
                    // SPEC §2.1: the daemon may never make the tool less
                    // reliable than in-process. A deadline that expired is the
                    // one failure that is *expected* on this path — one
                    // `embed_batch` is a whole VecBatch::MAX page (up to
                    // ~44,800 tokens) — so continuing locally is the correct
                    // behaviour, not a workaround. Exactly one local backend:
                    // built on the first timeout and reused, so a pathological
                    // index pays one load, not one per page, and cannot loop.
                    Err(e) if remote::is_timeout(&e) => {
                        let t = std::time::Instant::now();
                        let mut b = build_local(emb.runtime())?;
                        let out = b.embed_batch(texts)?;
                        // The load is named in the same line that names the
                        // reason: `embedder_load` was captured before this
                        // could happen, so the cost would otherwise be
                        // invisible inside `embed`.
                        eprintln!(
                            "daemon unavailable, running in-process for the rest of this \
                             run: {e:#} ({} texts, {:.1} KB — page too large for the daemon \
                             deadline; falling back is correct but costs a duplicate embed, \
                             +{} ms model load)",
                            texts.len(),
                            page_kb(texts),
                            t.elapsed().as_millis()
                        );
                        *local = Some(Box::new(b));
                        *fallback_pages += 1;
                        Ok(out)
                    }
                    // A busy refusal is explicitly fallback-eligible too: it
                    // is a CAPACITY signal (queue full), not a correctness
                    // disagreement like the hard errors below — the daemon
                    // answered, immediately, and told us it has no lane for
                    // this page. `is_busy` keeps it distinct from `is_timeout`
                    // so the log line tells the truth: nothing expired, the
                    // daemon was saturated. It shares the timeout arm's
                    // shape (abandon the daemon for the rest of the run)
                    // because re-probing a demonstrably-full queue would just
                    // collect more refusals — unlike a deadline, which may be
                    // one oversized page, a full queue is a statement about
                    // the next pages too.
                    Err(e) if remote::is_busy(&e) => {
                        let t = std::time::Instant::now();
                        let mut b = build_local(emb.runtime())?;
                        let out = b.embed_batch(texts)?;
                        eprintln!(
                            "daemon busy, running in-process for the rest of this \
                             run: {e:#} ({} texts, {:.1} KB — embed queue full; +{} ms model \
                             load)",
                            texts.len(),
                            page_kb(texts),
                            t.elapsed().as_millis()
                        );
                        *local = Some(Box::new(b));
                        *fallback_pages += 1;
                        Ok(out)
                    }
                    // Every other failure stays a hard error: the daemon
                    // refused (model mismatch, protocol error), so quietly
                    // re-embedding locally would hide a real disagreement.
                    Err(e) => Err(e),
                }
            }
        }
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        match self {
            Backend::Local { emb, .. } => emb.chunk_input(path, body),
            Backend::Remote { emb, .. } => emb.chunk_input(path, body),
        }
    }
    fn query_input(&self, query: &str) -> String {
        match self {
            Backend::Local { emb, .. } => emb.query_input(query),
            Backend::Remote { emb, .. } => emb.query_input(query),
        }
    }
}

/// Resolve the socket override: `--socket` flag, else `EGR_SOCKET`, else the
/// default resolution in `daemon::socket`. One function so `serve`, `search`,
/// `index` and `status` cannot disagree about which socket they mean.
pub fn socket_override(flag: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    if let Some(p) = flag {
        return Some(p.to_path_buf());
    }
    match std::env::var_os("EGR_SOCKET") {
        Some(v) => Some(std::path::PathBuf::from(v)),
        None => None,
    }
}

/// Pick the backend for this invocation, on a runtime the caller ALREADY
/// resolved (`commands::runtime` owns that decision: an existing index's
/// recorded runtime is the authority). Never fails: an unreachable daemon is a
/// logged fallback, not an error, because the daemon is an optimization and
/// SPEC §7.0 forbids it from making the tool less reliable.
pub(crate) fn select(
    flag_socket: Option<&std::path::Path>,
    runtime: crate::infer::RuntimeKind,
) -> Result<Backend> {
    let socket = socket_override(flag_socket);
    if remote::disabled() {
        // Explicit request: no note (the caller asked for this),
        // in-process exactly as before the daemon existed.
        return build_local(runtime);
    }
    match remote::connect_or_spawn(socket.as_deref(), runtime) {
        Ok(emb) => {
            embedder::status_line(&format!(
                "embedder: {} (daemon {})",
                emb.model_id(),
                emb.socket_path().display()
            ));
            Ok(Backend::Remote {
                emb,
                local: None,
                fallback_pages: 0,
            })
        }
        Err(e) => {
            // Exactly one line, naming the reason (SPEC §7.0: no silent
            // failures). `{:#}` keeps the cause chain that says *why* — a bare
            // "daemon unavailable" would be unactionable. A deadline is a
            // distinct class from "no daemon": the daemon is alive and was
            // probably working on the request, so the message must not claim
            // otherwise.
            if remote::is_timeout(&e) {
                eprintln!(
                    "daemon unavailable, running in-process: {e:#} (connect deadline \
                     expired; the daemon may still be loading its model)"
                );
            } else {
                eprintln!("daemon unavailable, running in-process: {e:#}");
            }
            build_local(runtime)
        }
    }
}

fn build_local(runtime: crate::infer::RuntimeKind) -> Result<Backend> {
    let t = std::time::Instant::now();
    let (emb, load) = embedder::build_embedder_with(runtime)?;
    Ok(Backend::Local {
        emb,
        load,
        load_ms: t.elapsed().as_millis() as u64,
    })
}

/// Size of one page in KiB, for the fallback line only. Bytes/1024 keeps this
/// cheap enough to call on an error path that happens at most once per run.
fn page_kb(texts: &[String]) -> f64 {
    texts.iter().map(|t| t.len()).sum::<usize>() as f64 / 1024.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon::server::{self, Bound};
    use crate::embedder::STUB_DIM;
    use crate::infer::RuntimeKind;
    use std::path::PathBuf;
    use std::time::Duration;
    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("egr-test-select-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Run a stub daemon on `socket` for the life of the test.
    fn stub_daemon(socket: PathBuf) -> std::thread::JoinHandle<anyhow::Result<()>> {
        let Bound::Listening(listener) = server::bind(&socket).unwrap() else {
            panic!("bind");
        };
        let cfg = server::Config {
            socket,
            model_id: format!("stub-{STUB_DIM}"),
            dim: STUB_DIM,
            idle: Duration::from_secs(5),
        };
        std::thread::spawn(move || {
            server::serve(
                listener,
                cfg,
                crate::daemon::residents::Residents::with_stub_embedder(Box::new(
                    crate::embedder::StubEmbedder::new(STUB_DIM),
                )),
            )
        })
    }

    fn shutdown(socket: &std::path::Path) {
        let mut s = std::os::unix::net::UnixStream::connect(socket).unwrap();
        crate::proto::write_frame(
            &mut s,
            crate::proto::encode_request(&crate::proto::Request::Shutdown).as_bytes(),
        )
        .unwrap();
        let _ = crate::proto::read_frame(&mut s);
    }

    /// The headline requirement: the daemon path and the in-process path return
    /// identical vectors for identical text, so `search` results cannot differ.
    #[test]
    fn daemon_and_in_process_backends_produce_identical_vectors() {
        let _env = crate::testlock::env();
        // SAFETY: the env lock above serializes every test that reads these.
        unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
        let dir = tmp("ident");
        let socket = dir.join("i.sock");
        let handle = stub_daemon(socket.clone());

        let mut remote = select(Some(&socket), RuntimeKind::Ort).expect("select remote");
        assert!(remote.via_daemon(), "a listening daemon must be used");
        assert_eq!(remote.load_ms(), 0, "no model loaded in this process");
        assert_eq!(remote.load(), LoadTimings::default());

        let texts: Vec<String> = ["a", "b", "c c c"]
            .iter()
            .map(|t| remote.chunk_input("/x/f.rs", t))
            .collect();
        let got = remote.embed_batch(&texts).unwrap();

        // The in-process arm, built directly so no daemon can be consulted.
        let mut local = build_local(RuntimeKind::Ort).expect("build local");
        assert!(!local.via_daemon());
        let want = local.embed_batch(&texts).unwrap();
        assert_eq!(got, want, "vectors must be identical across the two paths");
        // And the ceremony, which is what the §9.1 cache key hashes.
        assert_eq!(
            remote.chunk_input("/x/f.rs", "body"),
            local.chunk_input("/x/f.rs", "body")
        );
        assert_eq!(remote.query_input("q"), local.query_input("q"));

        shutdown(&socket);
        handle.join().unwrap().unwrap();
        unsafe { std::env::remove_var("EGR_EMBEDDER") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `EGR_NO_DAEMON=1` must not touch the socket at all — even a live one.
    #[test]
    fn no_daemon_forces_the_in_process_path() {
        let _env = crate::testlock::env();
        // SAFETY: the env lock above serializes every test that reads these.
        unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
        unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
        let dir = tmp("nodaemon");
        let socket = dir.join("n.sock");
        let handle = stub_daemon(socket.clone());
        let b = select(Some(&socket), RuntimeKind::Ort).unwrap();
        assert!(!b.via_daemon(), "EGR_NO_DAEMON must win over a live daemon");
        assert_eq!(b.daemon_ms(), 0);
        unsafe { std::env::remove_var("EGR_NO_DAEMON") };
        shutdown(&socket);
        handle.join().unwrap().unwrap();
        unsafe { std::env::remove_var("EGR_EMBEDDER") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An explicit socket path that cannot be served must fall back, not fail,
    /// and the fallback must still produce working vectors.
    ///
    /// The spawn is made impossible at the socket, not at the binary: `select`
    /// resolves `egr-gpu` fine and then cannot create the socket's parent. A
    /// missing DIRECTORY used to be enough, but the daemon creates its runtime
    /// directory now, so with an `egr-gpu` on the search path the old premise was
    /// false and the test spawned a real daemon instead of falling back
    /// (2026-11-26).
    #[test]
    fn unreachable_daemon_falls_back_to_a_working_backend() {
        let _env = crate::testlock::env();
        // SAFETY: the env lock above serializes every test that reads these.
        unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
        // A REGULAR FILE where the socket directory would go, which is the only
        // shape that makes `resolve` fail: a merely MISSING directory is created
        // by `ensure_dir`, so the spawn succeeds. Measured 2026-11-26 under
        // `--profile iterate` (where `egr-gpu` exists): the daemon bound at
        // `missing-dir/x.sock`, `via_daemon()` was TRUE (this test failed), and
        // the daemon outlived the suite holding ~420 MB until killed by hand.
        let dir = tmp("fallback");
        let blocked = dir.join("blocked");
        std::fs::write(&blocked, b"not a directory").unwrap();
        let nowhere = blocked.join("x.sock");
        let mut b = select(Some(&nowhere), RuntimeKind::Ort).unwrap();
        assert!(!b.via_daemon(), "an unreachable daemon must fall back");
        assert_eq!(b.daemon_ms(), 0);
        let v = b.embed_batch(&["hello".to_string()]).unwrap();
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].len(), STUB_DIM as usize);
        unsafe { std::env::remove_var("EGR_EMBEDDER") };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn socket_override_prefers_the_flag_then_the_env() {
        let _env = crate::testlock::env();
        let flag = std::path::Path::new("/tmp/explicit.sock");
        assert_eq!(socket_override(Some(flag)), Some(flag.to_path_buf()));
        // SAFETY: the env lock above serializes every test that reads these.
        unsafe { std::env::set_var("EGR_SOCKET", "/tmp/from-env.sock") };
        assert_eq!(
            socket_override(None),
            Some(std::path::PathBuf::from("/tmp/from-env.sock"))
        );
        assert_eq!(socket_override(Some(flag)), Some(flag.to_path_buf()));
        unsafe { std::env::remove_var("EGR_SOCKET") };
        assert_eq!(socket_override(None), None);
    }

    /// The queue-full refusal maps to the FALLBACK arm, not the hard-error
    /// arm: a busy daemon is a capacity signal (SPEC §7.0 bounded queue), so a
    /// client refused mid-run must embed the page in-process, report it via
    /// `fallback_pages`, and abandon the daemon for the rest of the run — the
    /// same semantics as a timeout, distinguished in the log line only.
    /// Drives the REAL client against a fake daemon that always answers with
    /// the structured busy refusal.
    #[test]
    fn a_busy_refusal_falls_back_in_process_and_counts_the_page() {
        let _env = crate::testlock::env();
        // SAFETY: the env lock above serializes every test that reads these.
        unsafe { std::env::set_var("EGR_EMBEDDER", "stub") };
        let dir = tmp("busy");
        let socket = dir.join("b.sock");
        // A daemon that answers ping (identity) like the real one, then
        // refuses every embed with the structured busy answer — the exact
        // bytes the real `daemon/server.rs` emits on a full queue.
        let fake = std::thread::spawn({
            let socket = socket.clone();
            let listener =
                std::os::unix::net::UnixListener::bind(&socket).expect("bind fake busy daemon");
            move || {
                for i in 0..2 {
                    let (mut s, _) = listener.accept().unwrap();
                    // The request frame is consumed but not decoded: the
                    // fake answers by position (ping first, embeds after),
                    // which is the fixed order `select` + `embed_batch`
                    // produce.
                    let _ = crate::proto::read_frame(&mut s).unwrap();
                    let resp = if i == 0 {
                        // The connect ping — identity must check out or
                        // `select` never builds the remote backend.
                        crate::proto::Response::Ping {
                            version: "test".into(),
                            model_id: format!("stub-{STUB_DIM}"),
                            pid: 1,
                            uptime_s: 0,
                            dim: STUB_DIM,
                            // Empty `servable` = the pre-multi-model shape, so
                            // this fixture keeps exercising the STRICT equality
                            // branch of `RemoteEmbedder::connect`.
                            servable: Vec::new(),
                            residents: Vec::new(),
                        }
                    } else {
                        crate::proto::Response::error(
                            "embed queue is full (32 pending pages) — this daemon is saturated, not broken",
                            "the client falls back in-process for this page; retry later or run with --no-daemon",
                        )
                    };
                    let body = crate::proto::encode_response(&resp).unwrap();
                    crate::proto::write_frame(&mut s, body.as_bytes()).unwrap();
                }
            }
        });
        let mut b = select(Some(&socket), RuntimeKind::Ort).unwrap();
        assert!(b.via_daemon());
        let v = b
            .embed_batch(&["hello".to_string(), "world".to_string()])
            .expect("a busy refusal must fall back, not fail");
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].len(), STUB_DIM as usize);
        assert_eq!(b.fallback_pages(), 1, "the refused page must be counted");
        // And the next page goes straight to the (now local) backend without
        // touching the socket again.
        let v2 = b.embed_batch(&["again".to_string()]).unwrap();
        assert_eq!(v2.len(), 1);
        assert_eq!(b.fallback_pages(), 2);
        assert!(b.via_daemon(), "via_daemon reports how the run STARTED");
        fake.join().unwrap();
        unsafe { std::env::remove_var("EGR_EMBEDDER") };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
