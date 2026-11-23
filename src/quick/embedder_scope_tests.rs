//! Unit tests for the `--embedder`-in-`quick` scope rule.
//!
//! Process-level proof (exit 2 + one JSON envelope, the stderr note, the
//! unchanged `--judge embedder` arm) is a manual run on the binary; these tests
//! pin the DECISION and its wording, which is what a refactor can silently
//! flip. `standing` needs no env lock: every input is a parameter.
//!
//! The calls pass `judge_explicit = true` where the intent is "the DEFAULT judge
//! is in force but its artifacts are staged", because the real
//! `judge_explicit = false, default judge` arm probes the disk for hs1's
//! weights (`stage_two_uses_embedder`) and its verdict legitimately differs
//! between a staged box and a bare one. The fallback arm is covered explicitly
//! by `unstaged_hs1_fallback_consumes_the_selection`, which drives the same
//! predicate the run uses.

use super::embedder_scope::{Standing, standing};
use crate::config::Backend;
use crate::judge::Choice;

/// The defect this module exists for: `--embedder gemma` with the default
/// judge used to be accepted and silently ignored. It must be a usage error
/// whose message states the real structure and whose hint NAMES the flag that
/// does what the user meant — the `EGR_EMBEDDER=hs1` → `--judge hs1`
/// precedent, with `--judge embedder` as the named remedy here.
#[test]
fn explicit_embedder_with_default_judge_is_rejected() {
    let s = standing(
        Some("gemma"),
        None,
        Backend::Gemma,
        Choice::DEFAULT,
        true,
        false,
    );
    let (msg, hint) = s.refusal().expect("must be a refusal");
    assert!(matches!(s, Standing::Reject { .. }), "{s:?}");
    assert!(msg.contains("--embedder gemma"), "names the value: {msg}");
    assert!(msg.contains("no effect on `quick`"), "{msg}");
    assert!(msg.contains("stage 1"), "must explain the structure: {msg}");
    assert!(msg.contains("static filter"), "{msg}");
    assert!(msg.contains("stage 2"), "{msg}");
    assert!(msg.contains("--judge embedder"), "the only use: {msg}");
    assert!(
        hint.contains("--judge embedder"),
        "the hint must name the working flag: {hint}"
    );
    assert!(s.note().is_none(), "a rejection carries no note");
}

/// The one flag arm that consumes the selection. `--judge embedder --embedder
/// X` is the documented way to use `--embedder` and today's behaviour must be
/// kept exactly: no refusal, no note.
#[test]
fn judge_embedder_consumes_the_selection() {
    for backend in [Backend::Auto, Backend::Stub, Backend::Gemma, Backend::F2llm] {
        let s = standing(Some("gemma"), None, backend, Choice::Embedder, true, false);
        assert_eq!(s, Standing::Silent, "judge embedder must stay untouched");
        assert!(s.note().is_none());
        assert!(s.refusal().is_none());
    }
}

/// The DEFAULT judge falls back to the embedder when hs1's artifacts are absent
/// (`judge::open_with`), and that fallback CONSUMES the selection. On such a box
/// `--embedder gemma` really does rank by gemma, so the gate must not reject it.
/// With no `--judge` named this is the `judge_explicit = false` arm, and it
/// resolves against the live disk; assert whichever branch this box is on, so
/// the test states the invariant rather than the box's inventory.
#[test]
fn unstaged_hs1_fallback_consumes_the_selection() {
    let staged = crate::infer::RuntimeKind::resolved()
        .map(|rt| crate::models::registry::judge_spec().ready(rt))
        .unwrap_or(false);
    let s = standing(
        Some("gemma"),
        None,
        Backend::Gemma,
        Choice::DEFAULT,
        false,
        false,
    );
    if staged {
        assert!(matches!(s, Standing::Reject { .. }), "hs1 staged: {s:?}");
    } else {
        assert_eq!(s, Standing::Silent, "hs1 absent → fallback consumes it");
    }
}

/// `--fast` runs no stage 2 at all, so `--embedder` is inert there too — the
/// same lie in a different shape, and the same refusal.
#[test]
fn fast_has_no_judge_so_embedder_is_rejected() {
    let s = standing(
        Some("gemma"),
        None,
        Backend::Gemma,
        Choice::DEFAULT,
        false,
        true,
    );
    assert!(matches!(s, Standing::Reject { .. }), "{s:?}");
}

/// A persisted shell export is NOT this invocation's mistake: `search` and
/// `index` legitimately read it, so `quick` must keep working and say one line.
#[test]
fn env_selection_is_a_note_not_an_error() {
    let s = standing(
        None,
        Some("gemma"),
        Backend::Gemma,
        Choice::DEFAULT,
        true,
        false,
    );
    assert!(s.refusal().is_none(), "must not fail a persisted export");
    let note = s.note().expect("must say one line");
    assert!(note.contains("'gemma'"), "names the value: {note}");
    assert!(note.contains("EGR_EMBEDDER"), "names the tier: {note}");
    assert!(note.contains("--judge embedder"), "{note}");
    // One line: no newline in the payload.
    assert!(!note.contains('\n'), "one stderr line only: {note:?}");
}

/// A config-file `backend`/`embedder` key is the same class as the env: loud
/// enough to name, quiet enough not to fail.
#[test]
fn config_file_selection_is_a_note() {
    let s = standing(None, None, Backend::F2llm, Choice::DEFAULT, true, false);
    assert!(s.refusal().is_none());
    let note = s.note().expect("must say one line");
    assert!(note.contains("'f2llm'"), "{note}");
    assert!(note.contains("config file"), "names the tier: {note}");
}

/// `auto` is the ABSENCE of a selection — nothing was asked for, so nothing was
/// ignored. This is the default-behaviour-unchanged pin: no note, no refusal.
#[test]
fn auto_is_silent() {
    let s = standing(None, None, Backend::Auto, Choice::DEFAULT, true, false);
    assert_eq!(s, Standing::Silent);
    assert!(s.note().is_none());
    assert!(s.refusal().is_none());
}

/// A junk `EGR_EMBEDDER` is dropped by `Config::merge_env`, so it cannot be the
/// tier that decided the backend — do not blame the user's shell for a
/// config-file choice.
#[test]
fn unparseable_env_does_not_claim_the_cause() {
    let s = standing(
        None,
        Some("nonsense"),
        Backend::Gemma,
        Choice::DEFAULT,
        true,
        false,
    );
    let note = s.note().expect("still a note");
    assert!(note.contains("(from a config file)"), "{note}");
    assert!(!note.contains("(from EGR_EMBEDDER)"), "{note}");
}

/// The flag outranks a persisted export, so the REFUSAL is what the user sees
/// even when both are present — the invocation they typed is the one to fix.
#[test]
fn explicit_flag_outranks_env_in_the_verdict() {
    let s = standing(
        Some("stub"),
        Some("gemma"),
        Backend::Stub,
        Choice::DEFAULT,
        true,
        false,
    );
    assert!(matches!(s, Standing::Reject { .. }), "{s:?}");
    let (msg, _) = s.refusal().expect("refusal");
    assert!(msg.contains("--embedder stub"), "{msg}");
}
