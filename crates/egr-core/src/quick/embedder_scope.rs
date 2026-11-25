//! What `--embedder` / `EGR_EMBEDDER` means to `quick`, and the refusal when it
//! means nothing.
//!
//! `quick` has no index embedder. Stage 1 is the FIXED `potion-code-16M-v2`
//! static filter (`potion::PotionEmbedder::open`) and stage 2 is the judge, which
//! reads the configured embedder only under `--judge embedder`
//! (`judge::open(Choice::Embedder)` → `build_embedder`). So the selection is
//! inert in every other run — and an inert flag that is accepted is a flag that
//! lies. Measured before this gate: `quick "where are chunk boundaries decided"
//! src --k 3 --json` and the same with `--embedder gemma` returned
//! byte-identical hits and cosines (`chunker.rs` 0.7417 in both) with
//! `embedder_load: 0` in both.
//!
//! The TIER decides the response, and that is why a blanket check would be
//! wrong:
//!   - `--embedder X` is typed at THIS invocation, so refusing it (exit 2,
//!     SPEC §7.4 usage class) is the only honest answer — the user asked for
//!     something the command does not do.
//!   - `EGR_EMBEDDER` and a config-file `backend` are PERSISTED state that
//!     `search`/`index` legitimately use. A user with `EGR_EMBEDDER=gemma`
//!     exported must not have every `quick` call start failing, so those get one
//!     stderr note (silent under `--quiet`, and silent for `auto`, which is the
//!     absence of a selection).
//!
//! Two arms consume the selection and must stay untouched, because the gate has
//! to follow the branch the run will actually take rather than the flag alone:
//! `--judge embedder`, and the DEFAULT judge's documented fallback to the
//! embedder when hs1's artifacts are not staged (`judge::open_with` — on such a
//! box `--embedder gemma` really does rank by gemma).
//!
//! Mirrors the existing precedent for this class: `EGR_EMBEDDER=hs1` is refused
//! by naming the flag that does what the user meant (`--judge hs1`); here the
//! named flag is `--judge embedder`.

use crate::config::Backend;
use crate::judge::Choice;

/// What one invocation's embedder selection means for `quick`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Standing {
    /// Nothing to say: the selection is consumed, or nothing was selected.
    Silent,
    /// A persisted selection the judge does not consume: one stderr note.
    Note {
        name: String,
        source: &'static str,
        judge: &'static str,
    },
    /// `--embedder` typed at this invocation with a judge that ignores it.
    Reject { name: String, judge: &'static str },
}

impl Standing {
    /// The stderr note, or `None` when this standing is not a note.
    pub(crate) fn note(&self) -> Option<String> {
        match self {
            Standing::Note {
                name,
                source,
                judge,
            } => Some(format!(
                "note: quick does not use the configured embedder '{name}' (from {source}): \
                 stage 1 is the fixed potion static filter and stage 2 is the {judge} judge, so \
                 --embedder/EGR_EMBEDDER selects a model only for --judge embedder"
            )),
            _ => None,
        }
    }

    /// `(message, hint)` for the usage refusal, or `None`.
    ///
    /// The hint must NAME the flag that does what the user meant — the same
    /// contract `EGR_EMBEDDER=hs1`'s refusal keeps.
    pub(crate) fn refusal(&self) -> Option<(String, &'static str)> {
        match self {
            Standing::Reject { name, judge } => Some((
                format!(
                    "--embedder {name} has no effect on `quick`: stage 1 is the fixed potion \
                     static filter and stage 2 is the {judge} judge, so --embedder only \
                     selects the model for --judge embedder"
                ),
                "pass --judge embedder to rank with that embedder, or drop --embedder",
            )),
            _ => None,
        }
    }
}

/// True when this run's stage 2 will end up on the embedder despite a non-
/// `embedder` `--judge`: `--fast` runs no judge at all, and `judge::open_with`
/// falls back only for a judge the user did NOT name.
///
/// An unresolvable `EGR_INFER_RUNTIME` answers `true` (do not reject): the run
/// itself then fails with the runtime error and exit 1, and preempting that with
/// a usage error about `--embedder` would hide the real defect. Not a silenced
/// failure — the failure is reported one layer down, by the code that owns it.
fn stage_two_uses_embedder(judge_explicit: bool, fast: bool) -> bool {
    if fast || judge_explicit {
        return false;
    }
    // The JUDGE's resolver, not the embedder's: since 2026-11-24 the judge seat
    // defaults to burn/Vulkan, and on a box with only the ONNX it downgrades to
    // ort (`judge::judge_runtime`). Asking `RuntimeKind::resolved()` here would
    // answer a question about the embedder and reject `--embedder X` on a box
    // where stage 2 really does fall back to the embedder.
    match crate::judge::judge_runtime() {
        Ok(rt) => !crate::models::registry::judge_spec().ready(rt),
        Err(_) => true,
    }
}

/// Decide the standing. Pure apart from the staged-artifact probe, and the
/// caller supplies what the config tiers resolved to, so the DECISION is
/// testable without a process environment.
///
/// `explicit` is the `--embedder` flag (already validated by `main`'s flag-error
/// pass, so a junk value never reaches here); `env` is the RAW `EGR_EMBEDDER`
/// (read before `Config::apply` writes it, which is why it is passed in rather
/// than re-read here); `backend` is the resolved tier-2/tier-3 value.
pub(crate) fn standing(
    explicit: Option<&str>,
    env: Option<&str>,
    backend: Backend,
    judge: Choice,
    judge_explicit: bool,
    fast: bool,
) -> Standing {
    if judge == Choice::Embedder || stage_two_uses_embedder(judge_explicit, fast) {
        return Standing::Silent;
    }
    if let Some(name) = explicit {
        return Standing::Reject {
            name: name.to_string(),
            judge: judge.as_str(),
        };
    }
    if backend == Backend::Auto {
        // `auto` is the absence of a selection: nothing was asked for, so
        // nothing was ignored.
        return Standing::Silent;
    }
    // Which tier decided it: `Config::load` merges files first and the
    // environment last, so an `EGR_EMBEDDER` that PARSES is what the value
    // came from; a junk value is dropped there and must not be blamed for the
    // file's choice.
    let source = match env {
        Some(v) if Backend::parse_public(v).is_some() => "EGR_EMBEDDER",
        _ => "a config file",
    };
    Standing::Note {
        name: backend.as_str().to_string(),
        source,
        judge: judge.as_str(),
    }
}

/// The `main` entry point: decide, then emit. Kept as ONE call so the argv layer
/// stays readable and the rule (and its measurements) live here.
pub(crate) fn check(
    explicit: Option<&str>,
    env: Option<&str>,
    backend: Backend,
    judge: Choice,
    judge_explicit: bool,
    fast: bool,
    json: bool,
) {
    let s = standing(explicit, env, backend, judge, judge_explicit, fast);
    enforce(s, json);
}

/// Emit the standing: a note (one line, stderr, `--quiet`-suppressed), a usage
/// refusal (exit 2: one JSON object on stdout under `--json` per constraint 10,
/// readable `error:`/`hint:` on stderr otherwise), or nothing.
pub(crate) fn enforce(standing: Standing, json: bool) {
    if let Some(note) = standing.note() {
        if !crate::commands::quiet() {
            eprintln!("{note}");
        }
        return;
    }
    let Some((message, hint)) = standing.refusal() else {
        return;
    };
    if json {
        println!(
            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
            crate::commands::json_str(&message),
            crate::commands::json_str(hint)
        );
    } else {
        eprintln!("error: {message}\nhint: {hint}");
    }
    std::process::exit(2);
}
