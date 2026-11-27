//! `egr drop`: unambiguous removal of a path (or the whole index).

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

use crate::store;

pub fn cmd_drop(root: &Path, path: Option<&str>, all: bool, json: bool) -> Result<()> {
    // Destructive intent must be unambiguous: `egr drop x --all` used to
    // silently prefer --all and wipe everything, discarding the path the
    // caller named. Same rule the MCP layer enforces; now the binary does too.
    if path.is_some() && all {
        bail!("drop takes either a path or --all, not both");
    }
    if path.is_none() && !all {
        bail!("specify a path or --all");
    }
    // X4: dropping never embeds — the EGR2 rowid map makes the vector file
    // derivable from the DB, so no model load is needed for either mode.
    let Some(mut st) = store::Store::open_existing(root)? else {
        bail!("not indexed: {}", root.display());
    };
    let (model, dim) = st.stored_backend()?;
    let dim: u32 = dim
        .parse()
        .with_context(|| format!("corrupt index dim {dim:?}"))?;
    // Read the marker on this path too, but do NOT gate on it: drop never
    // embeds, and the EGR2 rowid-map rewrite is derived from the DB, so both
    // arms are runtime-blind. What the read buys is validation — a corrupt
    // `runtime` row is a refusal here as it is everywhere, and the value
    // survives the rewrite because `meta` is never touched.
    let _runtime = st.stored_runtime()?;
    if all {
        let n = st.drop_all()?;
        store::write_vectors(&st.vec_path, dim, &[], &[], &model)?;
        if json {
            println!("{{\"dropped\":{n},\"scope\":\"all\"}}");
        } else {
            println!("dropped {n} chunks (all)");
        }
    } else if let Some(p) = path {
        // T4/R5: drop on a vanished (possibly relative) path. Build
        // candidate absolute strings in order and use the first that matches
        // stored index paths.
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(abs) = std::fs::canonicalize(Path::new(p)) {
            candidates.push(abs.display().to_string());
        }
        // root-relative normalized candidate
        let cand = if Path::new(p).is_absolute() {
            Path::new(p).to_path_buf()
        } else {
            root.join(p)
        };
        let mut norm = PathBuf::new();
        for c in cand.components() {
            norm.push(c);
        }
        candidates.push(norm.display().to_string());
        candidates.push(p.to_string());
        candidates.dedup();
        let mut matches: Vec<String> = Vec::new();
        for c in &candidates {
            let m = st.match_indexed_paths(c)?;
            if !m.is_empty() {
                matches = m;
                break;
            }
        }
        if matches.is_empty() {
            bail!("not indexed: {p}");
        }
        let mut n = 0usize;
        for m in &matches {
            n += st.delete_path(m)?;
        }
        if n == 0 {
            bail!("not indexed: {p}");
        }
        if json {
            println!("{{\"dropped\":{n},\"paths\":{}}}", matches.len());
        } else {
            println!("dropped {n} chunks from {} path(s)", matches.len());
        }
        // S7: rewrite vectors WITHOUT re-embedding — EGR2 rowid map makes
        // the vector file derivable from the DB alone.
        store::rebuild_vectors_from_db(&st)?;
    } else {
        bail!("specify a path or --all");
    }
    Ok(())
}
