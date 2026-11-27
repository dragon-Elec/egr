//! `egr index --dry-run`: predict a run without performing it.
//!
//! The promise is exact and narrow: the SAME walk (`collect_files`), the SAME
//! per-file filter (`index::indexable`), the SAME chunker — no model load, no
//! store, no `<root>/egr/`. That is constraint 7 (a read never creates state)
//! applied to a command that is otherwise pure writes; the acceptance test at
//! the bottom of this file runs both paths on one tree and compares counts.
//!
//! What it deliberately does NOT predict: tokenisation losses (that needs the
//! model), per-batch throughput on this machine (the estimate is the shipped
//! throughput model, `route::projected_seconds`), and the vector-file rebuild
//! cost. The JSON says `wrote: false` and carries only numbers it measured.

use anyhow::Result;
use std::path::{Path, PathBuf};

use crate::{ceremony, chunker, limits, store};

use super::index::indexable;
use super::{FileStats, json_str};

/// Chunks a real run would write, and the text volume behind them.
pub(crate) fn cmd_index_dry(
    root: &Path,
    target: &Path,
    files: Vec<PathBuf>,
    mut stats: FileStats,
    json: bool,
) -> Result<()> {
    let t = std::time::Instant::now();
    // Read-only: `open_existing` returns `None` when there is no index and NEVER
    // creates one. `None` means every file is new, which is the truth.
    let st = store::Store::open_existing(root)?;
    // Identity without loading the model — the same call `serve` makes before it
    // binds. A dry run that loaded a 250 MB embedder to count chunks would be a
    // dry run nobody runs on a cold box. The runtime here only decides which
    // model READINESS is checked against; counts are runtime-independent, and a
    // dry run deliberately does not probe for a GPU (no subprocess).
    let (model_id, dim) = crate::remote::identity(crate::infer::RuntimeKind::resolved()?)?;
    let kind = ceremony::Kind::from_model_id(&model_id);
    let digest = ceremony::document_digest(kind);
    // §9.8, same refusal as the real run: reporting success for a chunk cap
    // the real run rejects would be the one answer a dry run must never give.
    // `limits::resolve` reads the model's limits table plus env only — no
    // tokenizer, no weights — so this stays load-free. `via_daemon: false`
    // because a dry run does not probe for a daemon; the only difference is
    // the daemon hint in the message.
    if let Some(l) = limits::resolve(kind)? {
        limits::preflight(&l, chunker::chunk_max_chars(), false)?;
    }

    let mut chunks = 0usize;
    let mut bytes = 0usize;
    for f in &files {
        let Some((text, meta)) = indexable(f, &mut stats)? else {
            continue;
        };
        let file_hash = blake3::hash(text.as_bytes()).to_hex().to_string();
        let fmtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let fpath = f.display().to_string();
        // The skip decision is the real one: same size/mtime/hash/digest tuple,
        // asked of the store that exists. Without an index every file is new.
        if let Some(st) = &st
            && st.file_unchanged(
                &fpath,
                meta.len() as i64,
                fmtime,
                &file_hash,
                &digest,
            )?
        {
            stats.unchanged += 1;
            continue;
        }
        stats.updated += 1;
        for c in chunker::chunk(&text) {
            chunks += 1;
            bytes += c.text.len();
        }
    }

    // Cached embeddings for this model: rows a real run would serve without
    // inference. Bounded by `--dry-run`'s "no writes" promise — it is a count,
    // not a probe per chunk.
    let cached = match &st {
        Some(st) => st.cached_vectors(&model_id, dim)?,
        None => 0,
    };
    let est = crate::quick::route::projected_seconds(chunks as f64, false, 0);
    let walk_ms = t.elapsed().as_millis() as u64;

    // 28 KB of text printed as "0.0 MB" reads as "nothing to embed"; a real
    // corpus (4 MB+) is unreadable in KB. Same unit choice `index` never needed
    // because it prints chunk counts only.
    let text_h = if bytes >= 1_048_576 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else {
        format!("{} KB", bytes / 1024)
    };

    if json {
        // Every skip category is present even at zero (the same stable-key rule
        // `index --json` follows), and `wrote` is the contract in one field.
        println!(
            "{{\"dry_run\":true,\"wrote\":false,\"root\":{},\"target\":{},\"model\":{},\
             \"files_seen\":{},\"files_would_update\":{},\"files_unchanged\":{},\
             \"chunks\":{},\"bytes\":{},\"cached_vectors\":{},\"est_seconds\":{:.2},\
             \"skipped\":{{\"binary\":{},\"too_big\":{},\"non_utf8\":{},\"failed\":{}}},\
             \"timings_ms\":{{\"walk\":{},\"total\":{}}}}}",
            json_str(&root.display().to_string()),
            json_str(&target.display().to_string()),
            json_str(&model_id),
            stats.seen,
            stats.updated,
            stats.unchanged,
            chunks,
            bytes,
            cached,
            est,
            stats.binary,
            stats.too_big,
            stats.non_utf8,
            stats.failed,
            walk_ms,
            t.elapsed().as_millis() as u64
        );
    } else if !super::quiet() {
        // "would embed N of M" — NOT "indexed N of M". On a warm tree every
        // file is unchanged and the run would embed nothing; printing
        // `updated + unchanged` (what the real line prints, because it keeps
        // both) reads as "42 files queued" next to "42 unchanged". `M` is the
        // indexable set, so the two numbers share a denominator.
        eprintln!(
            "dry run: {} of {} files would be embedded | {} chunks ({text_h}) | \
             {} cached | ~{est:.1}s | model={model_id} | nothing written",
            stats.updated,
            stats.updated + stats.unchanged,
            chunks,
            cached
        );
    }
    stats.warn_on_skips();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The acceptance property, both halves: a dry run creates NOTHING, and its
    /// chunk count equals what a real `index` then writes. Same tree, same
    /// chunker, one stub embedder (`EGR_EMBEDDER=stub`), so the comparison is
    /// about counting, not inference.
    #[test]
    fn dry_run_writes_nothing_and_matches_a_real_index() {
        let _env = crate::testlock::env();
        unsafe {
            std::env::set_var("EGR_EMBEDDER", "stub");
            std::env::set_var("EGR_NO_DAEMON", "1");
        }
        let dir = std::env::temp_dir().join(format!("egr-dry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..4 {
            std::fs::write(
                dir.join(format!("note{i}.txt")),
                format!("note {i}: {}", "alpha beta gamma ".repeat(40 + i)),
            )
            .unwrap();
        }
        // One binary file, so the skip path is exercised and counted.
        std::fs::write(dir.join("blob.bin"), [0u8, 1, 2, 3]).unwrap();

        let mut stats = FileStats::default();
        let files = super::super::fs::collect_files(&dir, &dir, &mut stats, false).unwrap();
        cmd_index_dry(&dir, &dir, files, stats, true).unwrap();
        assert!(
            !dir.join("egr").exists(),
            "a dry run must not create <root>/egr/"
        );

        // What the dry run counted, from the same inputs.
        let mut stats = FileStats::default();
        let files = super::super::fs::collect_files(&dir, &dir, &mut stats, false).unwrap();
        let mut chunks = 0usize;
        for f in &files {
            if let Some((text, _)) = indexable(f, &mut stats).unwrap() {
                chunks += chunker::chunk(&text).len();
            }
        }
        assert!(chunks > 0, "fixture must produce chunks");
        assert_eq!(stats.binary, 1, "the NUL file is counted, not silently absent");

        // The real run writes exactly that many chunks.
        super::super::cmd_index(&dir, &dir, false, true, false, false).unwrap();
        let st = store::Store::open_existing(&dir).unwrap().unwrap();
        assert_eq!(st.count().unwrap() as usize, chunks);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
