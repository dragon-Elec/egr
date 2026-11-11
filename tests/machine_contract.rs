//! Machine-contract tests for the `search --json` no-results shape (SPEC
//! §7.4/§7.2), observed on the REAL binary: a no-result run in `--json`
//! mode is the documented success object with `results: []` — never the
//! bare text `no results`, which a `JSON.parse(stdout)` caller hit as a
//! SyntaxError on a successful exit before v0.7.1. Human mode keeps the
//! literal text (documented, and special-cased by the MCP wrapper).
//!
//! All runs use the `stub` backend (no model artifacts, milliseconds) and
//! `--no-daemon` where a daemon would otherwise be auto-spawned.

use std::path::PathBuf;
use std::process::{Command, Output};

fn exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_egr"))
}

struct Env {
    dir: PathBuf,
    root: PathBuf,
}

fn tmp(tag: &str) -> Env {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-env-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let root = dir.join("root");
    std::fs::create_dir_all(&root).expect("create root");
    Env { dir, root }
}

impl Env {
    fn setup(self) -> Self {
        std::fs::write(
            self.root.join("doc.txt"),
            "the execution provider is selected here\nand the serial queue owns the model\n",
        )
        .expect("write corpus");
        let out = self.egr(&["--no-daemon", "index", ".", "--json"]);
        assert!(
            out.status.success(),
            "index failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        self
    }

    fn egr(&self, args: &[&str]) -> Output {
        Command::new(exe())
            .args(["--embedder", "stub"])
            .args(args)
            .env("EGR_EMBEDDER", "stub")
            .env_remove("EGR_SOCKET")
            .env_remove("ORT_DYLIB_PATH")
            .current_dir(&self.root)
            .output()
            .expect("spawn egr")
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

fn bare_json_object(s: &str) -> bool {
    s.starts_with('{') && s.ends_with('}') && s.matches('{').count() == s.matches('}').count()
}

/// SPEC §7.4 / CLI.md `egr search`: a lexical-only query whose terms never
/// co-occur in one chunk (FTS5 ANDs terms) is the legitimate `no results`
/// case. In `--json` mode that must be the documented success object with
/// `results: []` — before v0.7.1 this path printed the bare text
/// `no results` with exit 0, which a `JSON.parse(stdout)` caller hit as a
/// SyntaxError on a successful exit.
#[test]
fn json_no_results_is_an_empty_object_not_bare_text() {
    let env = tmp("nores").setup();
    let out = env.egr(&[
        "--no-daemon",
        "search",
        "zzz-never-matches-anything",
        "--vector-weight",
        "0",
        "--json",
    ]);
    assert!(out.status.success(), "exit must be 0, got {}", out.status);
    let body = stdout(&out);
    assert_ne!(body, "no results", "bare text must not appear in --json mode");
    assert!(bare_json_object(&body), "stdout must be one JSON object: {body}");
    assert!(body.contains("\"results\":[]"), "{body}");
    assert!(body.contains("\"query\":\"zzz-never-matches-anything\""), "{body}");
    assert!(body.contains("\"k\":10"), "{body}");
    assert!(body.contains("\"files\":0"), "{body}");
    assert!(body.contains("\"suppressed_same_file\":0"), "{body}");
    // Zeros contract holds on a no-result run: the vector leg was weighted
    // out, so its stages must be provably elided (SPEC §2.5/§7.2).
    assert!(body.contains("\"embedder_load\":0"), "{body}");
    assert!(body.contains("\"query_embed\":0"), "{body}");
    assert!(body.contains("\"vector_scan\":0"), "{body}");
    assert!(body.contains("\"timings_ms\":"), "{body}");
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// The vanished-`--path` arm of the same contract: `no results` (exit 0),
/// never an error — and in `--json` mode the same empty success object.
#[test]
fn json_vanished_path_is_an_empty_object_not_bare_text() {
    let env = tmp("vanished").setup();
    let out = env.egr(&[
        "--no-daemon",
        "search",
        "execution",
        "--path",
        "no-such-dir",
        "--json",
    ]);
    assert!(out.status.success(), "exit must be 0, got {}", out.status);
    let body = stdout(&out);
    assert_ne!(body, "no results", "bare text must not appear in --json mode");
    assert!(bare_json_object(&body), "stdout must be one JSON object: {body}");
    assert!(body.contains("\"results\":[]"), "{body}");
    assert!(body.contains("\"query\":\"execution\""), "{body}");
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// Human mode keeps the literal `no results` — that output is useful,
/// documented for humans, and the MCP wrapper special-cases it. Only the
/// `--json` branch changed in v0.7.1.
#[test]
fn human_no_results_stays_bare_text() {
    let env = tmp("human-nores").setup();
    let out = env.egr(&[
        "--no-daemon",
        "search",
        "zzz-never-matches-anything",
        "--vector-weight",
        "0",
    ]);
    assert!(out.status.success(), "exit must be 0, got {}", out.status);
    assert_eq!(stdout(&out), "no results");
    let _ = std::fs::remove_dir_all(&env.dir);
}
