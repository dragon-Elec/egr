//! `egr status`: index inventory and the DB/vector-file consistency verdict.

use anyhow::Result;
use std::path::{Path, PathBuf};

use crate::remote::DaemonInfo;
use crate::store;

use super::json_str;

/// Per-file staleness counts for `status --check`: compare each indexed file's
/// stored (mtime, size) against the live tree using `freshness::StatCache`.
/// A read never creates state (constraint 7): the caller holds an
/// `open_existing` handle only.
fn staleness_counts(
    st: &crate::store::Store,
) -> anyhow::Result<(usize, usize, usize, usize, usize, Vec<(String, &'static str)>)> {
    let mut stmt = st
        .db
        .prepare("SELECT path, mtime, size FROM files ORDER BY path")?;
    let rows: Vec<(String, i64, i64)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<Result<_, _>>()?;
    let mut cache = crate::freshness::StatCache::new();
    let mut total = 0usize;
    let mut fresh = 0usize;
    let mut changed = 0usize;
    let mut deleted = 0usize;
    let mut unknown = 0usize;
    let mut nonfresh: Vec<(String, &'static str)> = Vec::new();
    for (path, mtime, size) in rows {
        total += 1;
        let f = cache.check(&path, mtime, size);
        match f.stale {
            crate::freshness::Stale::Fresh => fresh += 1,
            crate::freshness::Stale::Changed => {
                changed += 1;
                nonfresh.push((path, "changed"));
            }
            crate::freshness::Stale::Deleted => {
                deleted += 1;
                nonfresh.push((path, "deleted"));
            }
            crate::freshness::Stale::Unknown => {
                unknown += 1;
                nonfresh.push((path, "unknown"));
            }
        }
    }
    Ok((total, fresh, changed, deleted, unknown, nonfresh))
}

/// Both artifacts must agree on EVERYTHING they encode: one row per chunk
/// (`count`) and the vector width (`dim`).
///
/// The dim check is not decoration: the EGR2 header carries its own `dim` and
/// `search` compares the query vector against it, so a stale-dim `vectors.bin`
/// with a coincidentally matching count used to print `consistent` while every
/// cosine it would produce was computed against the wrong width. Verdict
/// vocabulary stays `consistent` / `inconsistent` / `missing` — downstream
/// parsers key on those exact words — and the reason rides alongside in
/// `vectors_mismatch`.
fn verdict(vec_path: &Path, db_dim: &str, total: u64) -> (&'static str, Option<String>) {
    let Ok(meta) = store::read_meta(vec_path) else {
        // Header unreadable/absent: the artifact is not usable at all. This is
        // the verdict, not an error to propagate — `status` still has a full
        // inventory to report, and `search` is the command that must refuse.
        return ("missing", None);
    };
    let mut reasons: Vec<String> = Vec::new();
    if meta.count as u64 != total {
        reasons.push(format!("row count {} != {total} chunks", meta.count));
    }
    // `meta` stores dim as text (written from `u32`); compare as numbers so a
    // formatted difference (e.g. a leading space) is not a false mismatch. A
    // non-numeric value is a real disagreement — reported below — not a panic
    // and not a silent pass.
    let db_dim_num = match db_dim.trim().parse::<u32>() {
        Ok(v) => Some(v),
        Err(_) => None,
    };
    if db_dim_num != Some(meta.dim) {
        reasons.push(format!("vector dim {} != model dim {db_dim}", meta.dim));
    }
    if reasons.is_empty() {
        ("consistent", None)
    } else {
        ("inconsistent", Some(reasons.join("; ")))
    }
}

pub fn cmd_status(root: &Path, json: bool, check: bool) -> Result<()> {
    // SPEC §7.0: the daemon object is part of every status answer, and its
    // absence is a normal value (`running:false`), never an error. Computed
    // first so even the "not indexed" arm reports it — an agent asking "is the
    // daemon up?" must not get a different answer depending on whether the cwd
    // happens to be indexed.
    // `EGR_SOCKET` matters here: a daemon started with an explicit `--socket`
    // is only findable if `status` reads the same override the client does.
    let daemon = crate::remote::status_json(crate::backend::socket_override(None).as_deref());
    let Some(st) = store::Store::open_existing(root)? else {
        if json {
            println!(
                "{{\"root\":{},\"indexed\":false,\"daemon\":{daemon}}}",
                json_str(&root.display().to_string())
            );
            return Ok(());
        }
        println!("root: {}", root.display());
        println!("not indexed — run `egr index <path>`");
        print_daemon_human(&daemon);
        return Ok(());
    };
    let (model, dim) = st.stored_backend()?;
    // The runtime that produced these vectors. `None` is a pre-recording index;
    // it is reported as `ort` (the compatibility default, see
    // `commands/runtime.rs`) WITH the `runtime_recorded` flag, so a consumer
    // can tell an assertion from an assumption.
    let runtime = st.stored_runtime()?;
    let runtime_name = runtime.map(|r| r.as_str()).unwrap_or("ort");
    let total = st.count()?;
    let paths: Vec<(String, i64)> = {
        let mut stmt = st
            .db
            .prepare("SELECT path, count(*) FROM chunks GROUP BY path ORDER BY path")?;
        let rows: Vec<rusqlite::Result<(String, i64)>> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect();
        rows.into_iter().collect::<Result<_, _>>()?
    };
    let (verdict, mismatch) = verdict(&st.vec_path, &dim, total);
    // `--check`: per-file staleness counts against the live tree. A read
    // never creates state (constraint 7): open_existing only, no writes.
    let check_counts: Option<(usize, usize, usize, usize, usize, Vec<(String, &'static str)>)> =
        if check {
            Some(staleness_counts(&st)?)
        } else {
            None
        };
    if json {
        let stale_json = match &check_counts {
            Some((total_f, fresh, changed, deleted, unknown, nonfresh)) => {
                let mut items = String::new();
                for (i, (p, s)) in nonfresh.iter().enumerate() {
                    if i > 0 {
                        items.push(',');
                    }
                    items.push_str(&format!(
                        "{{\"path\":{},\"status\":{}}}",
                        json_str(p),
                        json_str(s)
                    ));
                }
                format!(
                    ",\"stale\":{{\"files\":{},\"fresh\":{},\"changed\":{},\"deleted\":{},\"unknown\":{},\"paths\":[{}]}}",
                    total_f, fresh, changed, deleted, unknown, items
                )
            }
            None => String::new(),
        };
        println!(
            "{{\"root\":{},\"indexed\":true,\"model\":{},\"dim\":{},\"runtime\":{},\"runtime_recorded\":{},\"chunks\":{},\"paths\":{},\"vectors\":{},\"vectors_mismatch\":{},\"daemon\":{daemon}{}}}",
            json_str(&root.display().to_string()),
            json_str(&model),
            dim,
            json_str(runtime_name),
            runtime.is_some(),
            total,
            paths.len(),
            json_str(verdict),
            match &mismatch {
                Some(reason) => json_str(reason),
                None => "null".to_string(),
            },
            stale_json
        );
        return Ok(());
    }
    println!("root: {}", root.display());
    println!("model: {model} (dim {dim})");
    println!(
        "runtime: {runtime_name}{}",
        if runtime.is_some() {
            String::new()
        } else {
            " (not recorded — index predates runtime recording, treated as ort)".to_string()
        }
    );
    println!("chunks: {total} across {} paths", paths.len());
    match verdict {
        "consistent" => {
            // Re-read the header for the row/dim echo; a race here would show up
            // as the "inconsistent" arm below on the next run, never as a lie.
            let meta = store::read_meta(&st.vec_path)?;
            println!(
                "vectors: {} rows x dim {} (int8) — consistent",
                meta.count, meta.dim
            )
        }
        "missing" => println!("vectors: MISSING — rerun `egr index`"),
        _ => {
            let meta = store::read_meta(&st.vec_path)?;
            println!(
                "vectors: {} rows x dim {} — INCONSISTENT with DB ({total} chunks, model dim {dim}): {}; \
                 rerun `egr index`",
                meta.count,
                meta.dim,
                mismatch.as_deref().unwrap_or("unknown mismatch")
            )
        }
    }
    for (p, n) in paths.iter().take(40) {
        println!("  {n:>5}  {p}");
    }
    if paths.len() > 40 {
        println!("  ... and {} more paths", paths.len() - 40);
    }
    if check {
        if let Some((total_f, fresh, changed, deleted, unknown, nonfresh)) = &check_counts {
            println!(
                "stale: {} files — {} fresh, {} changed, {} deleted, {} unknown",
                total_f, fresh, changed, deleted, unknown
            );
            for (p, s) in nonfresh {
                println!("  {:>8}  {}", s, p);
            }
        }
    }
    print_daemon_human(&daemon);
    Ok(())
}

/// `status --fleet` (SPEC §7.0, fleet observability): every daemon in the
/// default socket dirs, one glance — the answer to "what is eating my RAM
/// and how do I kill it" when an f2llm and a gemma daemon (or several
/// explicit-socket ones) are up at once.
///
/// Absence is an answer, never an error: zero daemons is exit 0 with an
/// explicit "no daemons running" (an empty `fleet` array in --json), the
/// same rule as `daemon.running:false` in the per-root status. Daemons on
/// an explicit `--socket` outside the default dirs are not listed (a
/// filesystem-wide scan would be slow and permission-noisy); help text and
/// CLI.md say so.
pub fn cmd_status_fleet(json: bool) -> Result<()> {
    let fleet = crate::remote::scan_fleet();
    let running: Vec<(&PathBuf, &DaemonInfo)> = fleet
        .iter()
        .filter_map(|(s, i)| i.as_ref().map(|i| (s, i)))
        .collect();
    if json {
        let mut items = String::new();
        for (i, (socket, info)) in running.iter().enumerate() {
            if i > 0 {
                items.push(',');
            }
            items.push_str(&info.json_obj(socket));
        }
        // Nodes that exist but did not answer ride along as `null` entries:
        // `[{...},{...},null]` keeps the array one-object-per-socket and the
        // skip visible on the machine path too (a note on stderr alone
        // would be invisible to a `2>/dev/null` caller).
        for _ in 0..fleet.len() - running.len() {
            if !items.is_empty() {
                items.push(',');
            }
            items.push_str("null");
        }
        println!("{{\"fleet\":[{items}]}}");
        return Ok(());
    }
    for (socket, info) in running.iter() {
        println!(
            "daemon: {} (pid {}, uptime {}s, rss {} MB, {} requests, {} resident)",
            socket.display(),
            info.pid,
            info.uptime_s,
            info.rss_mb,
            info.requests_served,
            info.residents.len()
        );
    }
    for (socket, _) in fleet.iter().filter(|(_, i)| i.is_none()) {
        println!("daemon: {} not answering (left alone)", socket.display());
    }
    if fleet.is_empty() {
        println!("no daemons running");
    }
    Ok(())
}

/// Human rendering of the daemon object. The JSON is the contract; this exists
/// so `egr status` answers "is it up?" without `jq`.
fn print_daemon_human(daemon_json: &str) {
    if let Some(rest) = daemon_json.strip_prefix("{\"running\":true") {
        // Fields are ours and fixed-order; slicing keeps one source of truth
        // (the JSON) instead of a second struct that could disagree.
        let field = |name: &str| -> Option<String> {
            let key = format!("\"{name}\":");
            let start = rest.find(&key)? + key.len();
            let tail = &rest[start..];
            let end = tail.find([',', '}']).unwrap_or(tail.len());
            Some(tail[..end].trim_matches('"').to_string())
        };
        let get = |n: &str| field(n).unwrap_or_else(|| "?".into());
        println!(
            "daemon: running (pid {}, uptime {}s, rss {} MB, {} requests) at {}",
            get("pid"),
            get("uptime_s"),
            get("rss_mb"),
            get("requests_served"),
            get("socket")
        );
    } else {
        let socket = daemon_json
            .rsplit_once("\"socket\":")
            .map(|(_, v)| v.trim_end_matches('}').trim_matches('"').to_string())
            .unwrap_or_default();
        println!("daemon: not running (socket would be {socket})");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The verdict must name a dim mismatch even when the row count agrees —
    /// the exact shape a stale-dim vectors.bin produces.
    #[test]
    fn dim_mismatch_is_inconsistent() {
        let dir = std::env::temp_dir().join("egr-test-status-dim");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path: PathBuf = dir.join("vectors.bin");
        // Two rows at dim 8, matching the DB's 2 chunks.
        crate::store::write_vectors(&path, 8, &vec![vec![0.5f32; 8]; 2], &[1, 2], "t").unwrap();
        let (v, why) = verdict(&path, "8", 2);
        assert_eq!(v, "consistent", "matching count+dim must stay consistent");
        assert!(why.is_none());
        // Same count, different dim: the bug. Must be inconsistent AND named.
        let (v, why) = verdict(&path, "256", 2);
        assert_eq!(v, "inconsistent");
        let why = why.expect("a mismatch must carry a reason");
        assert!(
            why.contains("dim 8"),
            "reason must name the file dim: {why}"
        );
        assert!(why.contains("256"), "reason must name the model dim: {why}");
        // Count mismatch alone still reported.
        let (v, why) = verdict(&path, "8", 5);
        assert_eq!(v, "inconsistent");
        assert!(why.unwrap().contains("5"));
        // Absent file is `missing`, not a panic or an error.
        let gone = dir.join("nope.bin");
        assert_eq!(verdict(&gone, "8", 2).0, "missing");
    }
}
