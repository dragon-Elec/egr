//! `egr status`: index inventory and the DB/vector-file consistency verdict.

use anyhow::Result;
use std::path::Path;

use crate::store;

use super::json_str;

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
        reasons.push(format!(
            "row count {} != {total} chunks",
            meta.count
        ));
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
        reasons.push(format!(
            "vector dim {} != model dim {db_dim}",
            meta.dim
        ));
    }
    if reasons.is_empty() {
        ("consistent", None)
    } else {
        ("inconsistent", Some(reasons.join("; ")))
    }
}

pub(crate) fn cmd_status(root: &Path, json: bool) -> Result<()> {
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
    let total = st.count()?;
    let paths: Vec<(String, i64)> = {
        let mut stmt = st.db.prepare("SELECT path, count(*) FROM chunks GROUP BY path ORDER BY path")?;
        let rows: Vec<rusqlite::Result<(String, i64)>> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect();
        rows.into_iter().collect::<Result<_, _>>()?
    };
    let (verdict, mismatch) = verdict(&st.vec_path, &dim, total);
    if json {
        println!(
            "{{\"root\":{},\"indexed\":true,\"model\":{},\"dim\":{},\"chunks\":{},\"paths\":{},\"vectors\":{},\"vectors_mismatch\":{},\"daemon\":{daemon}}}",
            json_str(&root.display().to_string()),
            json_str(&model),
            dim,
            total,
            paths.len(),
            json_str(verdict),
            match &mismatch {
                Some(reason) => json_str(reason),
                None => "null".to_string(),
            }
        );
        return Ok(());
    }
    println!("root: {}", root.display());
    println!("model: {model} (dim {dim})");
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
    print_daemon_human(&daemon);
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
        assert!(why.contains("dim 8"), "reason must name the file dim: {why}");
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
