//! CLI command implementations, split out of the former monolithic `main.rs`
//! (pure move: no logic touched, public surface unchanged).
//!
//! Module map:
//!   - `fs`     — path canonicalization, walk exclusion, `collect_files`
//!   - `force`  — `index --force`'s park/restore of the previous index
//!   - `index`  — `egr index`
//!   - `quick`  — `egr quick` (one-shot, no index)
//!   - `search` — `egr search`
//!   - `status` — `egr status`
//!   - `drop`   — `egr drop`
//!   - `check_burn` — `--check-burn`, the numerics gates between runtimes
//!
//! `Detail`, `FileStats` and the two JSON/error-by-class helpers are shared by
//! more than one command (and by `main()`'s dispatch), so they live here and
//! are re-exported by this module; `main.rs` imports them from `commands::`.

mod drop;
// `quick` (in `src/quick/`) reuses `index`'s walker — one walker, one set of
// ignore rules, so the two commands cannot drift (§2.7). `pub(crate) mod`
// instead of `mod`: the module is referenced as `crate::commands::fs` from
// outside this directory.
mod force;
pub(crate) mod fs;
mod index;
mod index_dry;
mod quick;
mod runtime;
mod search;
mod status;
mod verify;

pub use drop::cmd_drop;
pub use index::cmd_index;
pub use quick::{cmd_quick, resolve_judge, resolve_knobs, resolve_locator};
pub use search::cmd_search;
pub use status::{cmd_status, cmd_status_fleet};
pub use verify::{VerifyArgs, cmd_verify};

/// True when human chatter is suppressed: `--quiet` sets `EGR_QUIET`, and the
/// MCP wrapper sets `EGR_MCP_QUIET` for callers that cannot pass argv. Same
/// predicate as `embedder::status_line`; kept here so a NEW telemetry line
/// cannot invent its own notion of quiet and leak into a machine run.
pub fn quiet() -> bool {
    std::env::var_os("EGR_QUIET").is_some() || std::env::var_os("EGR_MCP_QUIET").is_some()
}

/// `--detail`/`--show` level parsing (one definition, used by `search` and
/// `quick`; a rejected value is a usage error handled by the caller — exit 2,
/// per SPEC §7.4). Lives beside `Detail` so the parser and the enum cannot
/// drift; `main` re-imports it.
pub fn parse_detail(s: &str) -> anyhow::Result<Detail> {
    match s {
        "paths" => Ok(Detail::Paths),
        "snippet" => Ok(Detail::Snippet),
        "full" => Ok(Detail::Full),
        other => Err(anyhow::anyhow!(
            "--detail must be paths, snippet or full (got '{other}')"
        )),
    }
}

/// How much of each hit to emit. `paths` is the cheap list; `snippet` adds a
/// term-centred 160-char match line so an agent can judge a hit in one call;
/// `full` is the legacy `--show` behaviour (whole chunk body, ≤2000 chars per
/// hit — roughly 5K tokens at k=10).
#[derive(Clone, Copy, PartialEq)]
pub enum Detail {
    Paths,
    Snippet,
    Full,
}

/// Per-command outcome telemetry. §2.5: no silent successes; every skip
/// is named and counted.
#[derive(Default)]
pub(crate) struct FileStats {
    pub(crate) seen: usize,
    pub(crate) unchanged: usize,
    pub(crate) updated: usize,
    pub(crate) binary: usize,
    pub(crate) too_big: usize,
    pub(crate) non_utf8: usize,
    pub(crate) failed: usize,
    pub(crate) pruned: usize,
}

/// Re-exported from `egr-proto`: one escaper for the daemon wire, the CLI
/// envelopes and the resident tables, so a quoted path cannot encode two ways.
pub use egr_proto::json_str;

/// The `search --json` object for a run with no results (empty fusion or a
/// vanished `--path`): the documented success shape with `results: []`, not
/// the bare text `no results`, which a `JSON.parse(stdout)` caller hits as a
/// SyntaxError on exit 0 (SPEC §7.4). One definition because there are two
/// early-return sites (`vanished --path`, empty fusion) and a drifted pair
/// would be a regression no test could localise.
///
/// `timings_ms` carries the zeros contract (SPEC §2.5): all keys present,
/// each stage's real value when it ran, `0` where it was skipped. A caller
/// can still prove a leg did not run (`embedder_load == 0`) on a no-result
/// run — the proof does not depend on there being hits.
pub(crate) fn json_no_results(
    query: &str,
    k: usize,
    t: &SearchTimingsForJson,
    total_ms: u64,
) -> String {
    format!(
        "{{\"query\":{},\"k\":{},\"files\":0,\"suppressed_same_file\":0,\"results\":[],\"timings_ms\":{{\"embedder_load\":{},\"session_load\":{},\"tokenizer_load\":{},\"store_open\":{},\"query_embed\":{},\"vector_scan\":{},\"lexical\":{},\"resolve\":0,\"daemon\":{},\"fallback_pages\":{},\"via_daemon\":{},\"total\":{}}}}}",
        json_str(query),
        k,
        t.embedder_load,
        t.session_load,
        t.tokenizer_load,
        t.store_open,
        t.query_embed,
        t.vector_scan,
        t.lexical,
        t.daemon,
        t.fallback_pages,
        t.via_daemon,
        total_ms
    )
}

/// The subset of the per-stage timing split that a no-results early return
/// has already measured (`search`'s `StageTimings` is private to its module;
/// this is the projection both early-return sites fill in). Same key set as
/// the normal object, same zeros-mean-elided rule (SPEC §2.5).
#[derive(Default, Clone, Copy)]
pub(crate) struct SearchTimingsForJson {
    pub(crate) embedder_load: u64,
    pub(crate) session_load: u64,
    pub(crate) tokenizer_load: u64,
    pub(crate) store_open: u64,
    pub(crate) query_embed: u64,
    pub(crate) vector_scan: u64,
    pub(crate) lexical: u64,
    pub(crate) daemon: u64,
    pub(crate) fallback_pages: u64,
    pub(crate) via_daemon: bool,
}

/// Actionable next step for error classes that do not phrase it inline.
/// The hint carried ON the error, when the failing type knows its own remedy.
///
/// Preferred over [`default_hint`] because the type is beside the refusal: the
/// flag name cannot drift from the message that names it. Three typed refusals
/// exist today (`NoAdapter`, the daemon's permanent refusals, and
/// [`crate::models::root::MissingArtifacts`]); everything else falls to the
/// class map.
pub fn hint_from_chain(e: &anyhow::Error) -> Option<String> {
    if let Some(na) = e
        .chain()
        .find_map(|c| c.downcast_ref::<crate::infer::NoAdapter>())
    {
        return Some(na.hint().to_string());
    }
    // A runtime/index disagreement knows both names and both fixes, so the
    // generic "rebuild with the current model" hint below would be wrong.
    if let Some(mm) = e.chain().find_map(|c| {
        c.downcast_ref::<crate::commands::runtime::RuntimeMismatch>()
    }) {
        return Some(mm.hint());
    }
    // The daemon's permanent refusals already carry their remedy out of band;
    // `is_daemon_loss` also refuses to classify them transient.
    crate::daemon::residents::permanent_hint(e).map(str::to_string).or_else(|| {
        e.chain()
            .find_map(|c| c.downcast_ref::<crate::models::root::MissingArtifacts>())
            .map(|m| m.hint().to_string())
    })
}

pub fn default_hint(message: &str) -> String {
    let m = message.to_ascii_lowercase();
    if m.contains("empty query") {
        "pass real search terms".into()
    } else if m.contains("nothing can match") {
        "set at least one of --vector-weight / --lexical-weight above 0".into()
    } else if m.contains("no usable vulkan adapter") {
        // A missing adapter is an environment fact, and `--no-daemon` — the
        // hint this class used to get — leads into the exit-101 panic.
        "pass --infer-runtime ort, or install a working Vulkan ICD (burn has no \
         CPU device: ORT owns the CPU seat)"
            .into()
    } else if m.contains("the daemon exited while scoring") {
        // The daemon DIED; `retry; --no-daemon` is the wrong advice (T4 §2.1:
        // that is how the same failure becomes exit 101 with empty stdout).
        "read the last line of the daemon log named here — it says why the daemon \
         died, and the same command in-process fails the same way"
            .into()
    } else if m.contains("one-shot scorer failed") || m.contains("must run in `egr-gpu`") {
        // The judge's last resort needs the daemon BINARY even when no daemon is
        // wanted. `--no-daemon` would pick the same failing path, so the
        // daemon-loss advice below would send an agent into a second failure.
        "install the `egr-gpu` binary beside `egr` (`cargo build -p egr-gpu`), or point \
         EGR_GPU_BIN at it, then retry"
            .into()
    } else if is_daemon_loss(&m) {
        // A daemon that died, refused, or never came up mid-request is a
        // SPEC §7.0 daemon problem, not a usage mistake: the model is fine and
        // the SAME command embedded in-process would succeed. The remedy is to
        // retry (the daemon auto-respawns) or bypass the daemon entirely. This
        // class is what a `--json` caller needs when the socket drops under it
        // — without it the hint was the generic "run with --help for usage",
        // which sends an agent to the wrong place entirely.
        "retry; if it keeps failing, pass --no-daemon to embed in-process".into()
    } else if m.contains("not indexed") || m.contains("index empty") {
        "run `egr index <path>` for that root first".into()
    } else if m.contains("refusing to mix") {
        "re-run `egr index --force` to rebuild with the current model".into()
    } else if m.contains("inconsistent") {
        "re-run `egr index` to rebuild the vector file".into()
    } else if m.contains("not accessible") || m.contains("no such file") {
        "check the path exists and is readable".into()
    } else {
        "run with --help for usage".into()
    }
}

/// True when a failure message describes losing or failing to reach the
/// daemon mid-request (SPEC §7.0). The marker strings are the ones the daemon
/// client and lifecycle actually emit (`src/remote/`): a connect failure, a
/// mid-run hangup or truncated frame, the spawn/ping deadline, or a structured
/// daemon refusal. Kept as one predicate so `default_hint` and any future
/// caller classify the class identically.
fn is_daemon_loss(m: &str) -> bool {
    // A DAEMON DEATH is its own class (handled before this predicate) and so is
    // a missing Vulkan adapter.
    if m.contains("the daemon exited while scoring") || m.contains("no usable vulkan adapter") {
        return false;
    }
    // A PERMANENT refusal is not a daemon loss, even though it arrives in a
    // "daemon refused ..." envelope. The daemon answered correctly and the
    // same command in-process fails identically, so the transient hint
    // ("retry", "--no-daemon") sends the caller in the wrong direction. The
    // refusal text already names the real fix (rebuild with the feature, ask
    // for a supported runtime), so the generic classifier must stand aside.
    if m.contains("this refusal will not change by retrying")
        || m.contains("score request — permanent:")
        || m.contains("rebuild with `cargo build --release --features")
        || m.contains("does not support the")
        || m.contains("no embedder in this build matches model_id")
    {
        return false;
    }
    const MARKERS: &[&str] = &[
        "daemon",
        "connection closed before any request",
        "connection refused",
        "read frame",
        "declared frame length",
        "truncated frame",
        "did not answer",
        "did not come up",
    ];
    MARKERS.iter().any(|k| m.contains(k))
}

impl FileStats {
    fn skip_summary(&self) -> String {
        let mut parts = Vec::new();
        for (n, label) in [
            (self.unchanged, "unchanged"),
            (self.binary, "binary"),
            (self.too_big, ">32MB"),
            (self.non_utf8, "non-utf8"),
            (self.failed, "failed"),
            (self.pruned, "pruned"),
        ] {
            if n > 0 {
                parts.push(format!("{n} {label}"));
            }
        }
        if parts.is_empty() {
            "no skips".into()
        } else {
            parts.join(", ")
        }
    }
    fn warn_on_skips(&self) {
        for (n, label) in [
            (self.binary, "binary"),
            (self.too_big, ">32MB"),
            (self.non_utf8, "non-utf8"),
            (self.failed, "failed"),
        ] {
            if n > 0 {
                eprintln!("warning: {n} files skipped ({label})");
            }
        }
    }
}

#[cfg(test)]
mod cli_tests;

/// The §7.4 error envelope for a COMMAND failure (exit 1), with the hint the
/// failing type carries, else the class map, else the message's own `— do X`
/// tail.
///
/// One definition because TWO binaries render it now (`egr` and `egr-gpu`):
/// `egr serve` execs the daemon, and a bind refusal raised inside that process
/// must produce a byte-identical object to one raised here, or an agent parsing
/// the stream sees two shapes for one failure class.
///
/// `{:#}` renders the whole anyhow chain ("a: b: c"), which is what a caller
/// needs; `hint` is the actionable half.
pub fn print_error_json(e: &anyhow::Error) {
    let full = format!("{e:#}");
    let class_hint = hint_from_chain(e).unwrap_or_else(|| default_hint(&full));
    let hint = if class_hint.starts_with("run with --help") {
        full.rsplit_once(" — ")
            .map(|(_, h)| h.to_string())
            .unwrap_or(class_hint)
    } else {
        class_hint
    };
    println!(
        "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
        json_str(&full),
        json_str(&hint)
    );
}

/// A `--json` run must never end with an empty stdout and exit 101
/// (constraint 10).
///
/// BACKSTOP only. The real fixes are the named refusals; this catches the shapes
/// they cannot cover — chiefly cubecl's device init, which does `.expect(..)` on
/// its own client thread, so the panic never crosses this thread's
/// `catch_unwind` (T4 §2.1, measured 2026-11-24: exit 101, 0 bytes on stdout).
///
/// The envelope is printed from the hook, then the process exits 1 in it. A
/// panic message is not a `{:#}` anyhow chain, so it is also printed to stderr
/// (the JSON stream is the contract; the backtrace stays where a human looks).
///
/// Installed by both binaries: `egr-gpu` runs the same model code, and its
/// stdout is a pipe to `egr` under `--oneshot` — where a bare panic would look
/// like a truncated frame.
pub fn install_json_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // Keep the default rendering (file:line, payload, backtrace hint) so
        // nothing a developer relies on is lost.
        prev(info);
        let msg = match info.payload().downcast_ref::<&str>() {
            Some(s) => (*s).to_string(),
            None => match info.payload().downcast_ref::<String>() {
                Some(s) => s.clone(),
                None => "panic (non-string payload)".to_string(),
            },
        };
        // The panicking thread, by name where it has one: cubecl's `expect`
        // runs on `egr-embed`-style workers, and knowing that is what separates
        // "our bug" from "the backend's init refused".
        let thread = std::thread::current().name().unwrap_or("<unnamed>").to_string();
        let envelope = format!(
            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
            json_str(&format!(
                "internal panic on thread `{thread}`: {msg} — this is a bug, not a \
                 usage error; the JSON contract still holds so a caller is not left \
                 guessing"
            )),
            json_str("re-run with the same arguments; if it repeats, this is an egr bug — \
                      `RUST_BACKTRACE=1` and the stderr trace will place it")
        );
        println!("{envelope}");
        // Flush before exiting: `std::process::exit` does not run destructors,
        // and an unflushed line buffer is exactly the empty stdout this exists
        // to prevent.
        if let Err(e) = std::io::Write::flush(&mut std::io::stdout()) {
            eprintln!("could not flush the panic envelope: {e}");
        }
        std::process::exit(1);
    }));
}

/// Emit the §7.4 envelope on stdout (when `--json`) with the usage hint and
/// exit 2. One definition for every argv-level usage failure: rejected flag
/// names (via `Cli::try_parse`), rejected flag VALUES (`--embedder bogus`,
/// `--threads 0`, `--detail zzz`, …) and structural argv errors. Exit 2 is
/// the documented class for "your invocation is malformed" (SPEC §7.4):
/// an agent that branches on it must see the SAME code whether clap or the
/// value validator caught the mistake — before v0.7.1 value errors exited 1
/// and misrouted exactly that agent.
pub fn usage_fail(json_errors: bool, e: &anyhow::Error) -> ! {
    if json_errors {
        let msg = format!("{e:#}");
        println!(
            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
            json_str(&msg),
            json_str("fix the arguments; see `egr --help`")
        );
    } else {
        // Human mode: clap's own error rendering goes to stderr; match it so
        // the failure is visible on the same stream a human watches.
        eprintln!("error: {e:#}");
    }
    std::process::exit(2);
}
