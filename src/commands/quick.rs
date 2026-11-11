//! `egr quick <query> <path>`: one-shot retrieval over a never-indexed tree.
//!
//! Thin command layer: validates argv (k clamp, budget > 0, detail parsing
//! — same rules and warning text as `search`), runs the pipeline, renders.
//! All substance lives in `crate::quick`.

use anyhow::{Context, Result};
use std::path::Path;

use crate::commands::Detail;
use crate::quick::{self, QuickOptions};

pub(crate) fn cmd_quick(
    query: &str,
    target: &Path,
    k_in: usize,
    detail: Detail,
    per_file: usize,
    fast: bool,
    budget_s: f64,
    max_bytes: u64,
    no_ignore: bool,
    json: bool,
) -> Result<()> {
    let k = k_in.clamp(1, 100);
    if k != k_in {
        eprintln!("warning: k clamped {k_in} -> {k}");
    }
    if budget_s <= 0.0 {
        // clap validates this too; kept here for non-argv callers (tests).
        anyhow::bail!("--budget must be > 0 (got {budget_s})");
    }
    if max_bytes == 0 {
        anyhow::bail!("--max-bytes must be > 0 (got 0)");
    }
    if !target.exists() {
        anyhow::bail!(
            "path not accessible: {} — check the path exists and is readable",
            target.display()
        );
    }
    let opts = QuickOptions {
        query,
        target,
        k,
        per_file,
        fast,
        budget_s,
        max_bytes,
        no_ignore,
    };
    let out = quick::run(&opts).with_context(|| "quick failed")?;
    if json {
        println!("{}", quick::render::render_json(&out, query, k, detail));
    } else {
        if out.results.is_empty() {
            println!("no results");
        } else {
            quick::render::render_human(&out, query, detail);
        }
        // Human telemetry on stderr — same rule as `search`: stdout stays
        // the result list; silent under --quiet; inside the JSON object in
        // --json mode (which returned above).
        if !super::quiet() {
            eprintln!(
                "timings: walk={} static={} fts={} rerank={} embedder_load={} daemon={} \
                 via_daemon={} total={} mode={} est_seconds={:.1}s",
                out.timings.walk,
                out.timings.static_ms,
                out.timings.fts,
                out.timings.rerank,
                out.timings.embedder_load,
                out.timings.daemon,
                out.timings.via_daemon,
                out.timings.total,
                out.mode,
                out.est_seconds
            );
            // Skips are named, not counted silently (§2.5) — human mode only;
            // --json carries the same numbers inside the object.
            for (n, label) in [
                (out.stats.binary, "binary"),
                (out.stats.too_big, ">32MB"),
                (out.stats.non_utf8, "non-utf8"),
                (out.stats.failed, "failed"),
            ] {
                if n > 0 {
                    eprintln!("warning: {n} files skipped ({label})");
                }
            }
        }
    }
    Ok(())
}
