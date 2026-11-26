//! Machine-contract tests for the §7.4 exit-code taxonomy, observed on the
//! REAL binary: usage-class failures (rejected flag name OR value) exit 2
//! with one JSON envelope on stdout; command failures exit 1; success exits
//! 0 with a result object. Unit tests prove the emitters agree with
//! themselves; only a process test proves exit code + stdout as an agent
//! observes them.
//!
//! Also SPEC §2.6: out-of-range clamped flags must warn visibly —
//! `--vector-weight 9` was a silent clamp before v0.7.1 while the spec
//! promised a warning.
//!
//! All runs use the `stub` backend (no model artifacts, milliseconds) and a
//! private runtime dir, so nothing here can reach a developer's daemon.

mod support;

use std::process::Output;

/// These contracts are argv/stdout shapes: none of them needs a daemon, so
/// `EGR_NO_DAEMON=1` is environment-wide rather than per case.
type Sandbox = support::Sandbox;

fn tmp(tag: &str) -> Sandbox {
    Sandbox::new(tag)
}

fn egr(sb: &Sandbox, args: &[&str]) -> Output {
    sb.cmd_no_daemon()
        .args(["--embedder", "stub"])
        .args(args)
        .env("EGR_EMBEDDER", "stub")
        .output()
        .expect("spawn egr")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

fn bare_json_object(s: &str) -> bool {
    s.starts_with('{') && s.ends_with('}') && s.matches('{').count() == s.matches('}').count()
}

/// One row per §7.4 class. Before v0.7.1 the value classes exited 1 and
/// misrouted agents that branch on "exit 2 = fix my argv and retry".
#[test]
fn exit_code_taxonomy_per_class() {
    let sb = tmp("taxonomy");
    std::fs::write(
        sb.root.join("doc.txt"),
        "the execution provider is selected here\nand the serial queue owns the model\n",
    )
    .expect("write corpus");
    let out = egr(&sb, &["--no-daemon", "index", ".", "--json"]);
    assert!(
        out.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let cases: &[(&str, &[&str], i32)] = &[
        // (label, argv, expected exit) — all validated --json invocations.
        ("unknown flag", &["search", "doc", "--bogus", "--json"], 2),
        (
            "bad --embedder value",
            &["--embedder", "bogus", "search", "doc", "--json"],
            2,
        ),
        (
            "bad --threads value",
            &["--threads", "0", "search", "doc", "--json"],
            2,
        ),
        (
            "bad --detail value",
            &["--no-daemon", "search", "doc", "--detail", "zzz", "--json"],
            2,
        ),
        (
            "bad --attention-units value",
            &["--attention-units", "5", "search", "doc", "--json"],
            2,
        ),
        (
            "bad --budget value (quick)",
            &["quick", "doc", ".", "--budget=0", "--json"],
            2,
        ),
        (
            "bad --union-cap value (quick)",
            &["quick", "doc", ".", "--union-cap", "0", "--json"],
            2,
        ),
        (
            "bad --static-depth value (quick)",
            &["quick", "doc", ".", "--static-depth", "0", "--json"],
            2,
        ),
        (
            "bad --rerank-slice-words value (quick)",
            // `=` form so clap's hyphen detection does not swallow the value:
            // the negative reaches OUR validator (exit 2 with the hint).
            &["quick", "doc", ".", "--rerank-slice-words=-1", "--json"],
            2,
        ),
        (
            "successful search",
            &["--no-daemon", "search", "execution provider", "--json"],
            0,
        ),
    ];

    for (label, argv, want) in cases {
        let out = egr(&sb, argv);
        assert_eq!(
            out.status.code(),
            Some(*want),
            "{label}: exit {:?} (argv {argv:?}), expected {want}",
            out.status.code()
        );
        let body = stdout(&out);
        if *want == 0 {
            assert!(bare_json_object(&body), "{label}: {body}");
            assert!(!body.contains("\"error\":"), "{label}: {body}");
        } else {
            assert!(bare_json_object(&body), "{label} got: {body}");
            assert!(body.contains("\"error\":{\"message\":"), "{label}: {body}");
            assert!(body.contains("\"hint\":"), "{label}: {body}");
        }
    }

    // The OTHER class: a searchable request the index cannot answer — both
    // legs weighted out. Exit 1, envelope present, class-map hint (not the
    // generic usage hint) — so exit 1 vs 2 stays distinguishable by hint too.
    let out = egr(
        &sb,
        &[
            "--no-daemon",
            "search",
            "doc",
            "--vector-weight",
            "0",
            "--lexical-weight",
            "0",
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "command failure must exit 1");
    let body = stdout(&out);
    assert!(body.contains("\"error\":{\"message\":"), "{body}");
    assert!(
        body.contains("set at least one of --vector-weight / --lexical-weight above 0"),
        "{body}"
    );
}

/// SPEC §2.6: clamps are visible. `--vector-weight 9`/`--lexical-weight 99`\nhad no warning before v0.7.1 while the spec promised one.
#[test]
fn clamped_weights_warn_on_stderr() {
    let sb = tmp("clampwarn");
    std::fs::write(
        sb.root.join("doc.txt"),
        "the execution provider is selected here\n",
    )
    .expect("write corpus");
    let out = egr(&sb, &["--no-daemon", "index", ".", "--json"]);
    assert!(out.status.success());
    let out = egr(
        &sb,
        &[
            "--no-daemon",
            "search",
            "execution provider",
            "--vector-weight=9",
            "--json",
        ],
    );
    assert!(
        out.status.success(),
        "clamp is not an error: {}",
        out.status
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("warning: --vector-weight clamped 9 -> 4"),
        "the clamp must be visible: stderr={stderr}"
    );
}
