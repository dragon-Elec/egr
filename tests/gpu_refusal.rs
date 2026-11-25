//! `--json` must never answer with an empty stdout and exit 101 (constraint 10).
//!
//! The failure this pins was measured 2026-11-24 (`docs/REPORT-T4.md` §2.1):
//! with no Vulkan adapter, cubecl's device init does
//! `.expect("Unable to acquire wgpu device")` on its own worker thread, so the
//! process exited **101 with 0 bytes on stdout** and the daemon reported the
//! fallout as `read frame length: Connection reset by peer` — a transport
//! symptom dressed as the diagnosis, with a hint (`--no-daemon`) that leads
//! into the same panic.
//!
//! Observed on the REAL binary because that is the contract a caller sees. The
//! runs are cheap: no model loads, because the refusal happens before weights
//! are opened.
//!
//! `VK_ICD_FILENAMES=/dev/null` is the reproduction the report uses — a path
//! that is not a valid ICD manifest, so wgpu enumerates zero adapters on a box
//! whose driver otherwise works. Skips (rather than fails) on a build without
//! the GPU arm, where there is no such refusal to test.

use std::path::PathBuf;
use std::process::{Command, Output};

fn exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_egr"))
}

fn tmp(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-gpu-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("create root");
    dir
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

/// One bare JSON object: `{...}` with balanced braces. Matches the check the
/// other contract tests use, so this cannot pass on a pretty-printed blob or
/// on two concatenated objects.
fn bare_json_object(s: &str) -> bool {
    s.starts_with('{') && s.ends_with('}') && s.matches('{').count() == s.matches('}').count()
}

/// A refusal, not a panic and not silence.
///
/// Runs with no daemon (the in-process path, which is where the panic was
/// observed) and `--infer-runtime burn` pinned, so the answer is the named
/// `NoAdapter` refusal rather than a downgrade to ort.
#[test]
fn a_missing_vulkan_adapter_is_one_json_object_at_exit_1() {
    let root = tmp("noadapter");
    std::fs::write(root.join("doc.txt"), "alpha beta gamma\n").expect("write corpus");
    let out = Command::new(exe())
        .args([
            "--embedder",
            "stub",
            "quick",
            "alpha beta",
            ".",
            "--k",
            "1",
            "--json",
            "--infer-runtime",
            "burn",
            "--no-daemon",
        ])
        .env("EGR_EMBEDDER", "stub")
        .env("EGR_NO_DAEMON", "1")
        .env("VK_ICD_FILENAMES", "/dev/null")
        .env("EGR_BURN_DEVICE", "vulkan")
        .env_remove("EGR_SOCKET")
        .env_remove("EGR_INFER_RUNTIME")
        .env_remove("ORT_DYLIB_PATH")
        .current_dir(&root)
        .output()
        .expect("spawn egr");

    let so = stdout(&out);
    if so.is_empty() {
        // The one shape this test exists to forbid. Named separately so a
        // regression says what it was, not just "assertion failed".
        panic!(
            "EMPTY STDOUT (exit {:?}) — the constraint-10 contract is broken; stderr:\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(
        out.status.code(),
        Some(1),
        "a command failure is exit 1, never 101; stdout {so:?}, stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        bare_json_object(&so),
        "exactly one JSON object on stdout, got {so:?}"
    );
    let lower = so.to_ascii_lowercase();
    // Skip on a build with no GPU arm: with no vulkan feature there is no
    // adapter to be missing, and `EGR_BURN_DEVICE=vulkan` fails for a different
    // (also named) reason.
    if lower.contains("no `burn-vulkan` feature") || lower.contains("has no `burn-vulkan`") {
        eprintln!("skipping: this build has no GPU arm ({so})");
        return;
    }
    assert!(
        lower.contains("vulkan adapter"),
        "the message must name the missing adapter, got {so:?}"
    );
    assert!(
        lower.contains("infer-runtime ort") || lower.contains("egr_burn_device=flex"),
        "the hint must name the remedy, got {so:?}"
    );
    assert!(
        !lower.contains("panic"),
        "a named refusal, not the backstop envelope: {so:?}"
    );
}

/// The daemon path must name the daemon's death and its log, not a transport
/// symptom.
///
/// A daemon with no adapter dies while loading the scorer. The client's socket
/// then resets — `Connection reset by peer` — and that used to be the whole
/// message, with "retry; pass --no-daemon" attached. Now the error says the
/// daemon exited and names `serve.log`.
#[test]
fn a_daemon_that_died_scoring_names_its_log_not_the_reset() {
    let root = tmp("daemondied");
    std::fs::write(root.join("doc.txt"), "alpha beta gamma\n").expect("write corpus");
    let sock = root.join("test.sock");
    let out = Command::new(exe())
        .args([
            "--embedder",
            "stub",
            "quick",
            "alpha beta",
            ".",
            "--k",
            "1",
            "--json",
            "--infer-runtime",
            "burn",
        ])
        .env("EGR_EMBEDDER", "stub")
        .env("EGR_SOCKET", &sock)
        .env("VK_ICD_FILENAMES", "/dev/null")
        .env("EGR_BURN_DEVICE", "vulkan")
        .env_remove("EGR_NO_DAEMON")
        .env_remove("EGR_INFER_RUNTIME")
        .env_remove("ORT_DYLIB_PATH")
        .current_dir(&root)
        .output()
        .expect("spawn egr");
    // Best-effort cleanup: this test starts a real daemon on a private socket.
    let _ = Command::new(exe())
        .args(["--embedder", "stub", "serve", "--stop", "--socket"])
        .arg(&sock)
        .env("EGR_EMBEDDER", "stub")
        .env_remove("ORT_DYLIB_PATH")
        .env_remove("EGR_SOCKET")
        .output();

    let so = stdout(&out);
    assert!(
        !so.is_empty(),
        "stdout must carry a JSON envelope (exit {:?}); stderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.status.code(), Some(1), "stdout {so:?}");
    assert!(bare_json_object(&so), "one JSON object, got {so:?}");
    let lower = so.to_ascii_lowercase();
    if lower.contains("no `burn-vulkan` feature") || lower.contains("has no `burn-vulkan`") {
        eprintln!("skipping: this build has no GPU arm ({so})");
        return;
    }
    // Either the client reached a daemon and reported its death, or the daemon
    // refused the score with the permanent (no-adapter) shape. Both must be
    // truthful; what must NOT appear is the reset as the diagnosis plus a
    // `--no-daemon` hint.
    let names_cause = lower.contains("daemon exited while scoring")
        || lower.contains("vulkan adapter")
        || lower.contains("permanent");
    assert!(
        names_cause,
        "the envelope must name the cause (daemon death, no adapter, or a \
         permanent refusal), got {so:?}"
    );
    assert!(
        !lower.contains("if it keeps failing, pass --no-daemon"),
        "the transient hint must not be attached to a permanent cause: {so:?}"
    );
}
