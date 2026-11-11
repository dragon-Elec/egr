//! `egr index`: walk, chunk, store, then rebuild the vector file.

use anyhow::{bail, Context, Result};
use std::path::Path;

use crate::embedder::Embedder;
use crate::{chunker, embedder, store};

use super::fs::{canonical, collect_files, is_noise_dir, under_index_dir, MAX_FILE_BYTES};
use super::{json_str, FileStats};

pub(crate) fn cmd_index(
    root: &Path,
    target_in: &Path,
    force: bool,
    json: bool,
    no_ignore: bool,
) -> Result<()> {
    // N7: validate the target BEFORE any destructive action.
    let target = canonical(target_in)?;
    if !target.exists() {
        bail!("target does not exist: {}", target.display());
    }

    let mut stats = FileStats::default();
    let mut files = collect_files(root, &target, &mut stats, no_ignore)?;
    // belt-and-suspenders: walk already excluded these; keep the retain as
    // a second line of defense for direct-file targets without inflating
    // `seen` (walk is the single source of truth for counting).
    files.retain(|f| {
        !is_noise_dir(f)
            && !under_index_dir(root, f)
            && !f.starts_with(&target.join("target"))
    });

    if force {
        let dir = root.join("egr");
        if dir.exists() {
            std::fs::remove_dir_all(&dir).context("force wipe")?;
        }
    }

    let mut emb = embedder::build_embedder()?;
    let mut st = store::Store::open(root, emb.model_id(), emb.dim())?;
    let t0 = std::time::Instant::now();
    // Phase 1 progress: walking + chunking + storing. Separately reported from
    // phase 2 (embedding) because they fail differently and take different
    // times. Suppressed under --json/--quiet/non-tty.
    let show_progress = !json
        && std::env::var_os("EGR_QUIET").is_none()
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    let total_files = files.len();
    let mut done_files = 0usize;

    for f in &files {
        let Ok(meta) = std::fs::metadata(f) else {
            stats.failed += 1;
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            stats.too_big += 1;
            continue;
        }
        // binary sniff: NUL in first 8KB => skip (counted)
        {
            use std::io::Read;
            let mut fh = std::fs::File::open(f).with_context(|| f.display().to_string())?;
            let mut buf = [0u8; 8192];
            let n = fh.read(&mut buf).with_context(|| f.display().to_string())?;
            if buf[..n].contains(&0) {
                stats.binary += 1;
                continue;
            }
        }
        let Ok(text) = std::fs::read_to_string(f) else {
            stats.non_utf8 += 1;
            continue;
        };
        // R1: hash the (already in-memory) file content for the skip decision.
        let file_hash = blake3::hash(text.as_bytes()).to_hex().to_string();
        let fmtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let fpath = f.display().to_string();
        if st.file_unchanged(&fpath, meta.len() as i64, fmtime, &file_hash)? {
            stats.unchanged += 1;
            continue;
        }
        let rpath = f.display().to_string();
        let chunks = chunker::chunk(&text);
        let rows: Vec<store::ChunkRow> = chunks
            .iter()
            .map(|c| store::ChunkRow {
                path: rpath.clone(),
                start_line: c.start_line,
                end_line: c.end_line,
                hash: blake3::hash(c.text.as_bytes()).to_hex().to_string(),
                body: c.text.clone(),
            })
            .collect();
        st.replace_file(&rpath, meta.len() as i64, fmtime, &file_hash, &rows)?;
        stats.updated += 1;
        done_files += 1;
        if show_progress {
            eprint!(
                "\r  scanning {done_files}/{total_files} files ({} chunks)      ",
                st.count().unwrap_or(0)
            );
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
    }
    if show_progress {
        eprintln!(
            "\r  scanning {total_files}/{total_files} files — {} changed, {} new      ",
            stats.unchanged, stats.updated
        );
    }

    // prune vanished files under this target's scope
    stats.pruned = st.prune_missing_under(&target.display().to_string())?;
    // rebuild vector file from current DB state — STREAMED (S4) and
    // cache-aware (§9.1): bounded batches, only new embedded texts hit the
    // model, no all-bodies/all-texts/all-vecs triple copy.
    //
    // Progress: an index of a real tree is minutes of silence otherwise, and
    // `indexed: N of M` only appears at the very end — which reads as a hang.
    // Suppressed under --json (stdout must stay one object) and --quiet.
    let show_progress = !json
        && std::env::var_os("EGR_QUIET").is_none()
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    let t_vec = std::time::Instant::now();
    let mut last_print = std::time::Instant::now();
    let mut progress_cb = |done: usize, total: usize| {
        // Throttle: one line per second, or every completed chunk when the
        // run is short. Printing per batch on a slow model would spam.
        if last_print.elapsed().as_millis() < 1000 && done < total {
            return;
        }
        last_print = std::time::Instant::now();
        let pct = if total == 0 {
            100.0
        } else {
            (done as f64 / total as f64 * 100.0).min(100.0)
        };
        let elapsed = t_vec.elapsed().as_secs_f64();
        // ETA is only meaningful once something has actually finished.
        let eta = if done > 0 && done < total {
            let per = elapsed / done as f64;
            let left = (total - done) as f64 * per;
            format!(" eta {left:.0}s")
        } else {
            String::new()
        };
        eprint!(
            "\r  embedding {done}/{total} chunks ({pct:.0}%){eta}      "
        );
        let _ = std::io::Write::flush(&mut std::io::stderr());
    };
    let cb: Option<&mut dyn FnMut(usize, usize)> = if show_progress {
        Some(&mut progress_cb)
    } else {
        None
    };
    // Cache-aware rebuild (SPEC §9.1): embeds only chunks whose embedded
    // text has no valid row in `chunk_vectors` (key = its blake3; model_id
    // and dim gate every probe). The EGR2 output stays byte-identical to
    // the uncached path — the two writers share finish_vectors_file.
    let cache = store::rebuild_vectors_cached(
        &st,
        &mut emb,
        store::VecBatch::MAX,
        cb,
    )?;
    if show_progress {
        eprintln!(
            "\r  embedding done: {} chunks in {:.1}s{}",
            st.count()?,
            t_vec.elapsed().as_secs_f32(),
            " ".repeat(12)
        );
    }

    if json {
        // §2.5: every skip is counted and NAMED by category. Only the human
        // stderr line (`warn_on_skips`) carried these, so a machine call
        // (`index --json`) could not tell "12 files skipped as binary" from
        // "indexed cleanly" — the numbers were simply absent. Zero counts are
        // printed too: a stable key set is easier for a consumer than a
        // sometimes-there object, and cache_hits/cache_misses already follow
        // that rule.
        println!(
            "{{\"root\":{},\"files_seen\":{},\"files_updated\":{},\"files_unchanged\":{},\"chunks\":{},\"seconds\":{:.2},\"model\":{},\"pruned\":{},\"cache_hits\":{},\"cache_misses\":{},\"cache_pruned\":{},\"skipped\":{{\"binary\":{},\"too_big\":{},\"non_utf8\":{},\"failed\":{}}}}}",
            json_str(&root.display().to_string()),
            stats.seen,
            stats.updated,
            stats.unchanged,
            st.count()?,
            t0.elapsed().as_secs_f32(),
            json_str(emb.model_id()),
            stats.pruned,
            cache.hits,
            cache.misses,
            cache.pruned,
            stats.binary,
            stats.too_big,
            stats.non_utf8,
            stats.failed
        );
    } else {
        eprintln!(
            "indexed: {} of {} files | {} | {} chunks | {:.1}s | cache {} hit / {} new | model={}",
            stats.updated + stats.unchanged,
            stats.seen,
            stats.skip_summary(),
            st.count()?,
            t0.elapsed().as_secs_f32(),
            cache.hits,
            cache.misses,
            emb.model_id()
        );
    }
    stats.warn_on_skips();
    Ok(())
}
