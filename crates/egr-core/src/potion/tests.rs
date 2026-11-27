//! The static-seat gates: (a) the model's own arithmetic, (b) the daemon
//! actually serving it, (c) the tokenizer trap.
//!
//! **(a) is the numeric contract.** `quick`'s stage 1 must return the same
//! vector whether it comes from the ONNX graph through the runtime seam or from
//! the uint8 table walked by `quick::locator` — the path the MaxSim locator
//! already trusts at cosine 1.0. Two implementations, one number: min cosine
//! over every text, gated at 0.999999.
//!
//! **(b) is the process contract.** A REAL daemon, a real socket, and the
//! vectors that come back must pass the same gate — plus `stats` must list the
//! resident as `static` on `ort`, because a resident an operator cannot see is
//! a resident nobody will tune.

use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::embedder::Embedder;
use crate::potion::{spec, tokenizer_for_test, POTION_DIM};

/// The texts the gate runs on. Deliberately heterogeneous — prose, dense code,
/// and one body past the shipped tokenizer's 512-token cap (trap 1: truncation
/// silently hides the tail; this text proves it does not happen).
fn gate_texts() -> Vec<String> {
    vec![
        "the quick sort partitions around a pivot and recurses".to_string(),
        "fn read_config(path: &Path) -> Result<Config> { let s = fs::read_to_string(path)?; \
         toml::from_str(&s) }"
            .to_string(),
        // A lane still runs `ty check` before reporting; the loop's absence is
        // silent, so the belt stays on.
        "/// A lane still runs `ty check` before reporting. The loop's absence is \
         silent, so the belt stays on."
            .to_string(),
        "fn f(x: u32) -> u32 { x.wrapping_mul(2654435761) ^ 0x9e3779b9 }\n".repeat(80),
    ]
}

/// The pure-table path: mean of the raw dequantised rows over real tokens, then
/// ONE L2 normalisation — the graph's own order of operations
/// (`Gather -> Mul(mask) -> ReduceSum -> Div -> ReduceL2`).
fn table_vectors(texts: &[String]) -> Vec<Vec<f32>> {
    let dir = spec().dir();
    let table = crate::quick::locator::MaxSimTable::open(&dir.join("model_int8.onnx"))
        .expect("open the potion table");
    let tok = tokenizer_for_test().expect("potion tokenizer");
    texts
        .iter()
        .map(|text| {
            let enc = tok.encode(text.as_str(), true).expect("tokenize");
            let ids = enc.get_ids();
            assert!(!ids.is_empty(), "gate text tokenized to nothing");
            let mut acc = vec![0.0f32; POTION_DIM as usize];
            for &id in ids {
                let mut row = [0.0f32; crate::quick::locator::TABLE_DIM];
                table.raw_row_for_test(id, &mut row);
                for (a, r) in acc.iter_mut().zip(row.iter()) {
                    *a += *r;
                }
            }
            let n = ids.len() as f32;
            for a in acc.iter_mut() {
                *a /= n;
            }
            let norm = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
            for a in acc.iter_mut() {
                *a /= norm;
            }
            acc
        })
        .collect()
}

/// `(min cosine, max |delta|)` over two equal-shaped arms.
fn compare(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f32, f32) {
    assert_eq!(a.len(), b.len(), "arm sizes differ");
    let mut min_cos = 1.0f32;
    let mut max_delta = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len(), "vector widths differ");
        let c = crate::infer::numerics::cosine(x, y).expect("cosine over finite unit vectors");
        min_cos = min_cos.min(c);
        for (p, q) in x.iter().zip(y) {
            max_delta = max_delta.max((p - q).abs());
        }
    }
    (min_cos, max_delta)
}

/// Trap 1: the shipped tokenizer config says `max_length=512`. If that ever
/// takes effect again, 82% of `quick`'s chunks are silently half-embedded.
#[test]
fn the_tokenizer_does_not_truncate() {
    if !crate::quick::staged_or_skip() {
        return;
    }
    let tok = tokenizer_for_test().expect("potion tokenizer");
    let body = "fn f() { let x = 1; }\n".repeat(200);
    let enc = tok.encode(body.as_str(), true).expect("tokenize");
    assert!(
        enc.get_ids().len() > 512,
        "the tokenizer still caps at 512 ({} ids) — the graph accepts any length, so this \
         would hide the tail of every long chunk",
        enc.get_ids().len()
    );
    assert!(
        enc.get_overflowing().is_empty(),
        "truncation is still configured: {} overflow piece(s)",
        enc.get_overflowing().len()
    );
}

/// (a) The graph through the registry equals the table path.
#[test]
fn registry_vectors_match_the_table_path() {
    if !crate::quick::staged_or_skip() {
        return;
    }
    let texts = gate_texts();
    let want = table_vectors(&texts);

    let spec = spec();
    let (mut model, _t) = crate::infer::open_model(spec, crate::infer::RuntimeKind::Ort)
        .expect("open potion through the runtime seam");
    assert_eq!(model.dim(), POTION_DIM);
    let got = model.embed_batch(&texts).expect("embed");

    let (min_cos, max_delta) = compare(&got, &want);
    eprintln!("static gate (in-process): min cosine {min_cos:.9}, max |delta| {max_delta:.3e}");
    assert!(
        min_cos >= 0.999999,
        "in-process vectors drifted from the table path: min cosine {min_cos} \
         (max |delta| {max_delta:.3e})"
    );
    assert!(max_delta < 5e-6, "max |delta| {max_delta:.3e} is too large");
}

// ---------------------------------------------------------------------------
// (b) The real daemon
// ---------------------------------------------------------------------------

/// `<target>/release/egr`, found by walking this test binary's own ancestors.
///
/// The layout is not fixed: a unit-test binary lives under
/// `<target>/release/deps/` or `<target>/release/build/egr/<hash>/out/`, and
/// `CARGO_BIN_EXE_egr` is only defined for integration tests. The profile
/// directory is the stable anchor — the daemon this gate spawns must be the
/// binary built from THIS tree, not whatever is installed.
fn sibling_binary() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    for anc in exe.ancestors().skip(1) {
        if anc.file_name().and_then(|s| s.to_str()) == Some("release") {
            let bin = anc.join("egr");
            if bin.is_file() {
                return Some(bin);
            }
        }
    }
    None
}

/// Kills the child and removes its directory even when an assertion unwinds —
/// a leaked potion daemon holds ~200 MB and a socket nobody can find.
struct World {
    dir: PathBuf,
    child: Option<Child>,
}

impl Drop for World {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            match child.kill() {
                Ok(()) => {}
                // Already gone is the end state; anything else is worth a line.
                Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => {}
                Err(e) => eprintln!("static gate: could not kill daemon: {e}"),
            }
            match child.wait() {
                Ok(_) => {}
                Err(e) => eprintln!("static gate: could not reap daemon: {e}"),
            }
        }
        if let Err(e) = std::fs::remove_dir_all(&self.dir) {
            if e.kind() != std::io::ErrorKind::NotFound {
                eprintln!("static gate: could not remove {}: {e}", self.dir.display());
            }
        }
    }
}

fn ping_ok(socket: &Path) -> bool {
    (|| -> anyhow::Result<()> {
        let mut s = UnixStream::connect(socket)?;
        s.set_read_timeout(Some(Duration::from_millis(500)))?;
        let body = crate::proto::encode_request(&crate::proto::Request::Ping);
        crate::proto::write_frame(&mut s, body.as_bytes())?;
        crate::proto::read_frame(&mut s)?;
        Ok(())
    })()
    .is_ok()
}

#[test]
fn the_daemon_serves_static_vectors_and_lists_the_resident() {
    let _env = crate::testlock::env_shared();
    let Some(exe) = sibling_binary() else {
        eprintln!(
            "skipping the static daemon gate: no sibling `egr` binary next to {} — \
             run `cargo test --release`",
            std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        );
        return;
    };

    let dir = std::env::temp_dir().join(format!(
        "egr-static-gate-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("create gate dir");
    // The daemon refuses to bind in a directory it judges unsafe to share, and
    // it is right: a world-writable socket dir lets another user swap the node.
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .expect("private gate dir");
    }
    let socket = dir.join("static.sock");

    let mut world = World {
        dir: dir.clone(),
        child: None,
    };
    let child = Command::new(&exe)
        .arg("serve")
        .arg("--socket")
        .arg(&socket)
        .arg("--idle")
        .arg("60")
        // Never warm: this gate needs potion, and warming would load hs1 onto
        // the GPU for a test that scores nothing.
        .arg("--no-warm")
        .env_remove("EGR_EMBEDDER")
        .env_remove("EGR_INFER_RUNTIME")
        .env_remove("EGR_NO_DAEMON")
        .env_remove("EGR_SOCKET")
        .stdin(Stdio::null())
        .spawn()
        .expect("spawn the real daemon binary");
    world.child = Some(child);

    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline && !ping_ok(&socket) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(ping_ok(&socket), "daemon never answered ping at {}", socket.display());

    // The identity a client would compute without loading anything: the static
    // seat is not the index embedder, so `infer::identity` cannot name it.
    let spec = spec();
    let (model_id, dim) = (spec.identity)(spec).expect("potion identity");
    assert_eq!(dim, POTION_DIM);

    let mut remote = crate::remote::RemoteEmbedder::connect(
        &socket,
        &model_id,
        dim,
        crate::infer::RuntimeKind::Ort,
    )
    .expect("attach to the potion resident");

    let texts = gate_texts();
    let got = remote.embed_batch(&texts).expect("embed over the socket");
    assert_eq!(got.len(), texts.len());
    for (i, v) in got.iter().enumerate() {
        assert_eq!(v.len(), POTION_DIM as usize, "row {i} width");
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "row {i} is not unit-norm ({norm}) — the index contract"
        );
    }

    let want = table_vectors(&texts);
    let (min_cos, max_delta) = compare(&got, &want);
    eprintln!(
        "static gate (daemon): min cosine {min_cos:.9}, max |delta| {max_delta:.3e} over \
         {} vector(s)",
        got.len()
    );
    assert!(
        min_cos >= 0.999999,
        "daemon vectors drifted from the table path: min cosine {min_cos} \
         (max |delta| {max_delta:.3e})"
    );

    // `status --fleet` reads exactly this (the same `stats` decode), so the
    // assertion is about what an operator sees, not about an internal table.
    let fleet = crate::remote::scan_fleet_dirs(&[dir.clone()]);
    assert_eq!(fleet.len(), 1, "expected one socket in the gate dir: {fleet:?}");
    let info = fleet[0].1.as_ref().expect("the daemon must answer stats");
    let row = info
        .residents
        .iter()
        .find(|r| r.model_id == model_id)
        .unwrap_or_else(|| panic!("no potion resident in {:?}", info.residents));
    eprintln!(
        "static gate (fleet): kind {}, model {}, runtime {}",
        row.kind, row.label, row.runtime
    );
    assert_eq!(row.kind, "static", "a static filter is not an index embedder");
    assert_eq!(row.runtime, "ort");
    assert_eq!(row.label, "potion-code-16m-v2");
}
