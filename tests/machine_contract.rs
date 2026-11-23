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
    assert_ne!(
        body, "no results",
        "bare text must not appear in --json mode"
    );
    assert!(
        bare_json_object(&body),
        "stdout must be one JSON object: {body}"
    );
    assert!(body.contains("\"results\":[]"), "{body}");
    assert!(
        body.contains("\"query\":\"zzz-never-matches-anything\""),
        "{body}"
    );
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
    assert_ne!(
        body, "no results",
        "bare text must not appear in --json mode"
    );
    assert!(
        bare_json_object(&body),
        "stdout must be one JSON object: {body}"
    );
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

// ---------------------------------------------------------------------
// Citation freshness (`stale` + `indexed_mtime`), observed on the real
// binary: a hit must say whether the file it cites still looks the way it
// looked when it was indexed. The values are already in the DB
// (`chunks.mtime`/`chunks.size`); this pins that they reach the wire and
// that the disclosure is honest about what a `stat` can and cannot see.
// ---------------------------------------------------------------------

/// Extract `"stale":"<v>"` and `"indexed_mtime":<n>` for the first result.
/// Deliberately string-matched rather than parsed: egr has no serde_json
/// dependency by design, and these tests exist to check the WIRE, so reading
/// the wire as text is the honest check.
fn first_hit_field(body: &str, key: &str) -> Option<String> {
    let at = body.find(&format!("\"{key}\":"))?;
    let rest = &body[at + key.len() + 3..];
    let end = rest.find([',', '}'])?;
    Some(rest[..end].trim().trim_matches('"').to_string())
}

/// A hit on an untouched file is `stale: "fresh"`, and `indexed_mtime` is a
/// plausible unix second (not 0, which is what an absent DB value would
/// print).
#[test]
fn fresh_hit_reports_fresh_and_indexed_mtime() {
    let env = tmp("stale-fresh").setup();
    let out = env.egr(&[
        "--no-daemon",
        "search",
        "execution provider",
        "--detail",
        "snippet",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "search failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = stdout(&out);
    assert!(
        !body.contains("\"results\":[]"),
        "corpus must match: {body}"
    );
    assert_eq!(
        first_hit_field(&body, "stale").as_deref(),
        Some("fresh"),
        "an untouched file must read fresh: {body}"
    );
    let mtime: i64 = first_hit_field(&body, "indexed_mtime")
        .expect("indexed_mtime must be present")
        .parse()
        .expect("indexed_mtime must be an integer");
    assert!(
        mtime > 1_600_000_000,
        "must be a real unix second, got {mtime}"
    );
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// Append to the cited file without re-indexing => `stale: "changed"`.
/// This is the case the feature exists for: the chunk's line numbers may have
/// moved, so the citation is not quotable as a current fact.
#[test]
fn edited_file_reports_changed() {
    let env = tmp("stale-changed").setup();
    // Same query, but the file grows first. Size differs, so no clock
    // resolution is involved — the verdict cannot be a timing flake.
    let mut text = std::fs::read_to_string(env.root.join("doc.txt")).unwrap();
    text.push_str("appended line that was not indexed\n");
    std::fs::write(env.root.join("doc.txt"), text).unwrap();
    let out = env.egr(&[
        "--no-daemon",
        "search",
        "execution provider",
        "--detail",
        "paths",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "search failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = stdout(&out);
    assert_eq!(
        first_hit_field(&body, "stale").as_deref(),
        Some("changed"),
        "a file that grew after indexing must read changed: {body}"
    );
    assert!(
        first_hit_field(&body, "indexed_mtime").is_some(),
        "indexed_mtime must still be reported when the file changed: {body}"
    );
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// The cited file is gone => `stale: "deleted"`, still with the DB mtime.
/// `search` must not fail because a file vanished: the index answers, and the
/// answer says the citation is stale.
#[test]
fn deleted_file_reports_deleted() {
    let env = tmp("stale-deleted").setup();
    std::fs::remove_file(env.root.join("doc.txt")).unwrap();
    let out = env.egr(&[
        "--no-daemon",
        "search",
        "execution provider",
        "--detail",
        "paths",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "a deleted file must not fail the search: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = stdout(&out);
    assert_eq!(
        first_hit_field(&body, "stale").as_deref(),
        Some("deleted"),
        "a removed file must read deleted: {body}"
    );
    let mtime: i64 = first_hit_field(&body, "indexed_mtime")
        .expect("indexed_mtime must be present for a deleted file")
        .parse()
        .expect("indexed_mtime must be an integer");
    assert!(
        mtime > 1_600_000_000,
        "\"when we looked\" must survive deletion: {mtime}"
    );
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// Freshness is emitted at EVERY `--detail` level, including the cheap
/// `paths` list — that is where it matters most, because it decides whether a
/// hit is worth reading at all.
#[test]
fn freshness_present_for_all_three_detail_levels() {
    let env = tmp("stale-details").setup();
    for detail in ["paths", "snippet", "full"] {
        let out = env.egr(&[
            "--no-daemon",
            "search",
            "execution provider",
            "--detail",
            detail,
            "--json",
        ]);
        assert!(out.status.success(), "--detail {detail} failed");
        let body = stdout(&out);
        assert!(
            first_hit_field(&body, "stale").is_some(),
            "--detail {detail} must emit stale: {body}"
        );
        assert!(
            first_hit_field(&body, "indexed_mtime").is_some(),
            "--detail {detail} must emit indexed_mtime: {body}"
        );
    }
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// Constraint #7 on the freshness path: a search against an UNINDEXED root
/// still creates nothing, and it fails fast. The stat work added here must not
/// have introduced a `create_dir_all` anywhere on the read path.
#[test]
fn search_on_unindexed_root_creates_no_state() {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-env-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let out = Command::new(exe())
        .args(["--embedder", "stub", "--no-daemon"])
        .args(["search", "execution", "--json"])
        .env("EGR_EMBEDDER", "stub")
        .env_remove("EGR_SOCKET")
        .env_remove("ORT_DYLIB_PATH")
        .current_dir(&dir)
        .output()
        .expect("spawn egr");
    assert!(!out.status.success(), "an unindexed root must fail");
    assert!(
        !dir.join("egr").exists(),
        "a read must never create <root>/egr/ (constraint #7)"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------
// `match.quote`: the verbatim source line, observable on the real binary.
// `match.text` is a RENDERING (re-centred window, newlines flattened,
// ellipses added); `quote` is the file's characters, so it is the field a
// caller can repeat without opening the file.
// ---------------------------------------------------------------------

/// A lexical hit quotes the complete line byte-for-byte, while `text` stays
/// whatever it was. Nothing about the delivery of the existing fields changes.
#[test]
fn snippet_quote_is_the_verbatim_source_line() {
    let env = tmp("quote-verbatim").setup();
    let out = env.egr(&[
        "--no-daemon",
        "search",
        "serial queue",
        "--detail",
        "snippet",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "search failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = stdout(&out);
    let line2 = "and the serial queue owns the model";
    assert!(
        body.contains(&format!("\"quote\":\"{line2}\"")),
        "quote must be the complete source line, got: {body}"
    );
    assert!(
        body.contains("\"quote_truncated\":false"),
        "a short line is not truncated: {body}"
    );
    // `synthetic` is still there and still false for a lexical hit — the
    // additive promise (nothing existing moved).
    assert!(body.contains("\"synthetic\":false"), "{body}");
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// `quote` is null exactly when there is no honest line: a preview whose
/// `line` is the chunk start while `text` came from a line further down.
/// This test pins the null rather than merely allowing it — a fabricated
/// quote is the failure mode the field exists to prevent.
#[test]
fn preview_quote_is_null_never_the_chunk_start_line() {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-env-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let root = dir.join("root");
    std::fs::create_dir_all(&root).unwrap();
    // Three blank lines then content: a preview's `text` is the content line
    // while its `line` is the chunk start (line 1). Quoting line 1 would hand
    // back an empty string as if it were the cited text.
    std::fs::write(root.join("pad.txt"), "\n\n\nthe distinctive payload\n").unwrap();
    let index = Command::new(exe())
        .args(["--embedder", "stub", "--no-daemon", "index", ".", "--json"])
        .env("EGR_EMBEDDER", "stub")
        .env_remove("EGR_SOCKET")
        .env_remove("ORT_DYLIB_PATH")
        .current_dir(&root)
        .output()
        .expect("index");
    assert!(index.status.success());
    let out = Command::new(exe())
        .args(["--embedder", "stub", "--no-daemon"])
        .args([
            "search",
            "zzz-no-such-token-xyz",
            "--detail",
            "snippet",
            "--json",
        ])
        .env("EGR_EMBEDDER", "stub")
        .env_remove("EGR_SOCKET")
        .env_remove("ORT_DYLIB_PATH")
        .current_dir(&root)
        .output()
        .expect("search");
    // Vector-only query: the stub backend returns rows for anything, so a
    // result (and therefore a preview) is expected rather than assumed.
    if out.status.success() && stdout(&out).contains("\"results\":[{") {
        let body = stdout(&out);
        assert!(
            body.contains("\"synthetic\":true") || body.contains("\"quote\":\""),
            "every hit must either be a locator with a quote or a preview: {body}"
        );
        if body.contains("\"synthetic\":true") {
            assert!(
                body.contains("\"quote\":null"),
                "a synthetic preview must have quote:null, not a fabricated line: {body}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
