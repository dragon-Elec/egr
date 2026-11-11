//! CLI command implementations, split out of the former monolithic `main.rs`
//! (pure move: no logic touched, public surface unchanged).
//!
//! Module map:
//!   - `fs`     — path canonicalization, walk exclusion, `collect_files`
//!   - `index`  — `egr index`
//!   - `quick`  — `egr quick` (one-shot, no index)
//!   - `search` — `egr search`
//!   - `status` — `egr status`
//!   - `drop`   — `egr drop`
//!
//! `Detail`, `FileStats` and the two JSON/error-by-class helpers are shared by
//! more than one command (and by `main()`'s dispatch), so they live here and
//! are re-exported by this module; `main.rs` imports them from `commands::`.

mod drop;
// `quick` (in `src/quick/`) reuses `index`'s walker — one walker, one set of
// ignore rules, so the two commands cannot drift (§2.7). `pub(crate) mod`
// instead of `mod`: the module is referenced as `crate::commands::fs` from
// outside this directory.
pub(crate) mod fs;
mod index;
mod quick;
mod search;
mod status;

pub(crate) use drop::cmd_drop;
pub(crate) use index::cmd_index;
pub(crate) use quick::cmd_quick;
pub(crate) use search::cmd_search;
pub(crate) use status::cmd_status;

/// True when human chatter is suppressed: `--quiet` sets `EGR_QUIET`, and the
/// MCP wrapper sets `EGR_MCP_QUIET` for callers that cannot pass argv. Same
/// predicate as `embedder::status_line`; kept here so a NEW telemetry line
/// cannot invent its own notion of quiet and leak into a machine run.
pub(crate) fn quiet() -> bool {
    std::env::var_os("EGR_QUIET").is_some() || std::env::var_os("EGR_MCP_QUIET").is_some()
}

/// How much of each hit to emit. `paths` is the cheap list; `snippet` adds a
/// term-centred 160-char match line so an agent can judge a hit in one call;
/// `full` is the legacy `--show` behaviour (whole chunk body, ≤2000 chars per
/// hit — roughly 5K tokens at k=10).
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Detail {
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

/// Minimal JSON string escaper. Paths can contain quotes/backslashes and we
/// refuse to emit invalid JSON for a filename — that would break every
/// downstream parser silently.
pub(crate) fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Actionable next step for error classes that do not phrase it inline.
pub(crate) fn default_hint(message: &str) -> String {
    let m = message.to_ascii_lowercase();
    if m.contains("empty query") {
        "pass real search terms".into()
    } else if m.contains("nothing can match") {
        "set at least one of --vector-weight / --lexical-weight above 0".into()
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
        if parts.is_empty() { "no skips".into() } else { parts.join(", ") }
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
