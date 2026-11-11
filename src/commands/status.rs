//! `egr status`: index inventory and the DB/vector-file consistency verdict.

use anyhow::Result;
use std::path::Path;

use crate::store;

use super::json_str;

pub(crate) fn cmd_status(root: &Path, json: bool) -> Result<()> {
    let Some(st) = store::Store::open_existing(root)? else {
        if json {
            println!(
                "{{\"root\":{},\"indexed\":false}}",
                json_str(&root.display().to_string())
            );
            return Ok(());
        }
        println!("root: {}", root.display());
        println!("not indexed — run `egr index <path>`");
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
    if json {
        let verdict = match store::read_meta(&st.vec_path) {
            Ok(m) if m.count as u64 == total => "consistent",
            Ok(_) => "inconsistent",
            Err(_) => "missing",
        };
        println!(
            "{{\"root\":{},\"indexed\":true,\"model\":{},\"dim\":{},\"chunks\":{},\"paths\":{},\"vectors\":{}}}",
            json_str(&root.display().to_string()),
            json_str(&model),
            dim,
            total,
            paths.len(),
            json_str(verdict)
        );
        return Ok(());
    }
    println!("root: {}", root.display());
    println!("model: {model} (dim {dim})");
    println!("chunks: {total} across {} paths", paths.len());
    match store::read_meta(&st.vec_path) {
        Ok(m) if m.count as u64 == total => {
            println!("vectors: {} rows x dim {} (int8) — consistent", m.count, m.dim)
        }
        Ok(m) => println!(
            "vectors: {} rows — INCONSISTENT with DB ({total} chunks); rerun `egr index`",
            m.count
        ),
        Err(_) => println!("vectors: MISSING — rerun `egr index`"),
    }
    for (p, n) in paths.iter().take(40) {
        println!("  {n:>5}  {p}");
    }
    if paths.len() > 40 {
        println!("  ... and {} more paths", paths.len() - 40);
    }
    Ok(())
}
