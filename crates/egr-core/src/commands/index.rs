//! `egr index`: walk, chunk, store, then rebuild the vector file.

use anyhow::{Context, Result, bail};
use std::path::Path;

use crate::backend;
use crate::embedder::Embedder;
use crate::limits;
use crate::{ceremony, chunker, store};

use super::fs::{MAX_FILE_BYTES, canonical, collect_files, is_noise_dir, under_index_dir};
use super::{FileStats, json_str};

pub fn cmd_index(
    root: &Path,
    target_in: &Path,
    force: bool,
    json: bool,
    no_ignore: bool,
    dry_run: bool,
) -> Result<()> {
    // Stage timings (SPEC §2.5). `walk` is three disjoint stretches — the
    // directory collection, the per-file read/chunk/store loop, and the
    // vanished-file prune — summed, NOT the span from the first to the last.
    // Summing is what keeps the model load and store open (which sit between
    // them in program order) out of `walk`; billing them to it is exactly the
    // kind of conflation that made the old single `seconds` untrustworthy.
    // `total` is the command; the residual is load + open + output.
    let cmd_start = std::time::Instant::now();
    let mut walk_ns: u128 = 0;
    let mut collect_ns: u128 = 0;
    let embedder_load_ms: u64;
    let store_open_ms: u64;

    // N7: validate the target BEFORE any destructive action.
    let t = std::time::Instant::now();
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
        !is_noise_dir(f) && !under_index_dir(root, f) && !f.starts_with(&target.join("target"))
    });
    // The scan phase ends here. `--force`'s park lives outside every stage on
    // purpose: it is rebuild prep, it is rare, and folding it into `walk`
    // would make a forced run look like a slower walk than an unforced one.
    // It shows up in the `total` residual, named in the comment above.
    collect_ns += t.elapsed().as_nanos();

    // `--dry-run` predicts THIS run and writes nothing: the walk above is the
    // same one, so the file set cannot differ, and `index_dry` applies the same
    // per-file filters through `indexable()`. Placed before `backend::select`
    // (which loads a model) and before `Store::open` (which creates
    // `<root>/egr/`) — a dry run that creates the index directory would be a
    // read that changed state (constraint 7).
    if dry_run {
        return super::index_dry::cmd_index_dry(root, &target, files, stats, json);
    }

    // SPEC §7.0: daemon if one will serve us, in-process otherwise. Same
    // `Embedder` trait either way, so cache keys (blake3 of the exact text) and
    // therefore the rebuild are identical on both paths — only `timings_ms`
    // differs, with `embedder_load` = 0 when a daemon did the inference.
    //
    // The RUNTIME is resolved before the backend, and not from the environment
    // here: an existing index's `meta.runtime` is the authority (a fresh root
    // resolves through `resolved_embedder`). Passing it down is what keeps the
    // daemon request and the in-process load on the same population as the
    // vectors already in this file — see `commands/runtime.rs`.
    let runtime = super::runtime::for_index(root, force)?;
    let mut emb = backend::select(None, runtime)?;
    embedder_load_ms = emb.load_ms();
    let via_daemon = emb.via_daemon();
    let load = emb.load();
    // The document ceremony digest must be computed AFTER `cfg.apply()`
    // (which main ran before dispatch) — it reads the same resolved env the
    // chunker and the backends read, and the KIND comes from the selected
    // backend's model_id (auto-detection included), not a re-parse of
    // EGR_EMBEDDER. One digest per run: identical for every file, so the
    // skip comparison stays O(1) hashing per run, not per file.
    let ceremony_digest = ceremony::document_digest(ceremony::Kind::from_model_id(emb.model_id()));
    // §9.8: the translation that never existed between the chunker (CHARS)
    // and the model (TOKENS). Runs BEFORE any embedding and before the vector
    // rebuild, so `--chunk-max-chars 20000` on a 2048-token model refuses in
    // ~2 ms with the arithmetic instead of silently cutting every chunk's
    // tail. `chunk_max_chars()` is the EFFECTIVE cap (post-clamp, post-env),
    // not the raw argv: a second parse of the knob here would be a second
    // definition free to drift.
    //
    // The stub resolves to None (it hashes text; there is no tokenizer), so
    // this is a no-op for stub runs and every test that uses them.
    if let Some(l) = limits::resolve(ceremony::Kind::from_model_id(emb.model_id()))? {
        limits::preflight(&l, chunker::chunk_max_chars(), via_daemon)?;
    }
    // D1: `--force` must never strand a working index. Everything that can
    // refuse this run for a reason a rebuild would not fix has already run:
    // the target check, the walk, `backend::select` (a missing model, an
    // unusable runtime) and the §9.8 preflight (a chunk cap that provably
    // cannot fit the model). Wiping at the top made "your index is gone" the
    // message for all of them, and nothing replaced it.
    //
    // It is a RENAME to a sibling, not a delete, because `--force`'s primary
    // legitimate use is the model/dim swap that `Store::open` refuses — so the
    // old index must survive long enough for `open` to succeed on the new
    // identity, and must come back if it does not. The guard restores it on
    // any error or panic between here and the point the new index is committed.
    let mut parked: Option<super::force::Parked> = None;
    if force {
        parked = Some(super::force::park(root)?);
    }
    let t = std::time::Instant::now();
    let mut st = match store::Store::open(root, emb.model_id(), emb.dim()) {
        Ok(st) => st,
        Err(e) => {
            // The guard restores on drop; this is the branch that makes the
            // whole defect unreachable. The context names what happened so the
            // error the user sees is the CAUSE, not a mystery about where
            // their index went.
            return Err(e).context(if force {
                "index --force could not open the new index; the previous index was restored"
            } else {
                "open index"
            });
        }
    };
    store_open_ms = t.elapsed().as_millis() as u64;
    // Record the runtime BEFORE any vector is written. A crash between the
    // rebuild and the meta write would otherwise leave a burn-written index
    // with no `runtime` row, and rule 3 (commands/runtime.rs) reads a missing
    // row as ort — the exact silent mix this marker exists to prevent. A
    // recorded value here is either the one this run resolved or, on a plain
    // increment, the one the index already had; asserting that is one SELECT
    // and turns a race with another process into a refusal instead of a
    // rewrite.
    if let Some(recorded) = st.stored_runtime()? {
        if recorded != runtime {
            return Err(super::runtime::RuntimeMismatch {
                recorded: Some(recorded),
                requested: runtime,
            }
            .into());
        }
    }
    st.set_meta("runtime", runtime.as_str())?;
    let t_loop = std::time::Instant::now();
    // Phase 1 progress: walking + chunking + storing. Separately reported from
    // phase 2 (embedding) because they fail differently and take different
    // times. Suppressed under --json/--quiet/non-tty.
    let show_progress = !json
        && std::env::var_os("EGR_QUIET").is_none()
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    let total_files = files.len();
    let mut done_files = 0usize;
    // D3: the progress line needs a chunk count, and asking the DB for it per
    // file is a full `COUNT(*)` over `chunks` once per file — O(files × chunks)
    // on an index that is minutes long anyway. `replace_file` already knows
    // what it deleted and inserted, so the total is bookkeeping here. It is
    // seeded from one count so an incremental run (files unchanged, rows
    // already present) starts at the real number instead of 0, and it is only
    // read when progress is on — the `?` keeps a DB error from being reported
    // as "0 chunks", which is what the old `unwrap_or(0)` did.
    let mut chunk_total = if show_progress {
        st.count()? as usize
    } else {
        0
    };

    for f in &files {
        let Some((text, meta)) = indexable(f, &mut stats)? else {
            continue;
        };
        // R1: hash the (already in-memory) file content for the skip decision.
        let file_hash = blake3::hash(text.as_bytes()).to_hex().to_string();
        let fmtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let fpath = f.display().to_string();
        if st.file_unchanged(
            &fpath,
            meta.len() as i64,
            fmtime,
            &file_hash,
            &ceremony_digest,
        )? {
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
        let (removed, inserted) = st.replace_file(
            &rpath,
            meta.len() as i64,
            fmtime,
            &file_hash,
            &ceremony_digest,
            &rows,
        )?;
        // The running total tracks what the DB actually holds: the file's old
        // rows are gone and its new ones are in, in one transaction. Seeded
        // from a single count above, this stays equal to `st.count()`.
        chunk_total = chunk_total.saturating_sub(removed) + inserted;
        stats.updated += 1;
        done_files += 1;
        if show_progress {
            eprint!("\r  scanning {done_files}/{total_files} files ({chunk_total} chunks)      ");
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
    // Record the effective query task in meta so `search` can warn on a
    // mismatch (see ceremony::document_digest for why it is NOT in the
    // skip digest: documents embedded under different tasks are
    // byte-identical). Always written, zero or value alike — an absent row
    // and a mismatching one must not be distinguishable states, and a
    // stamped "" would make the search-time warning claim the index runs a
    // different task than it does.
    let qtask = std::env::var("EGR_QUERY_TASK").unwrap_or_else(|_| "code retrieval".to_string());
    st.set_meta("query_task", &qtask)?;
    // `seconds` keeps its historical meaning: from just before the file loop
    // through the end of the command (phase 1 + phase 2). The `timings_ms`
    // split below refines it without redefining it.
    walk_ns += collect_ns + t_loop.elapsed().as_nanos();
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
        eprint!("\r  embedding {done}/{total} chunks ({pct:.0}%){eta}      ");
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
    let cache = store::rebuild_vectors_cached(&st, &mut emb, store::VecBatch::MAX, cb)?;
    // The rebuild replaced every byte of `vectors.bin` and every chunk row is
    // committed (each `replace_file` is its own transaction). Only now is the
    // old index genuinely superseded, so only now may the park be released.
    if let Some(p) = parked.take() {
        p.commit();
    }
    // Read AFTER the rebuild: the daemon's socket counter accumulated one round
    // trip per embedded page. 0 on the in-process path.
    let daemon_ms = emb.daemon_ms();
    // Pages the daemon's deadline could not cover, embedded locally for the
    // rest of the run (SPEC §7.0): the number that keeps `via_daemon:true`
    // honest, because a positive value means this run's `embed` and `total`
    // are NOT a clean daemon measurement.
    let fallback_pages = emb.fallback_pages();
    if show_progress {
        eprintln!(
            "\r  embedding done: {} chunks in {:.1}s{}",
            st.count()?,
            t_vec.elapsed().as_secs_f32(),
            " ".repeat(12)
        );
    }

    if json {
        // `seconds` is computed before the JSON literal is built so the
        // formatting cost is not inside its window either.
        let seconds = t_loop.elapsed().as_secs_f32();
        // §2.5: every skip is counted and NAMED by category. Only the human
        // stderr line (`warn_on_skips`) carried these, so a machine call
        // (`index --json`) could not tell "12 files skipped as binary" from
        // "indexed cleanly" — the numbers were simply absent. Zero counts are
        // printed too: a stable key set is easier for a consumer than a
        // sometimes-there object, and cache_hits/cache_misses already follow
        // that rule.
        //
        // `timings_ms` (SPEC §2.5): the single `seconds` aggregates walk +
        // inference + quantization + fsync, which is why projected numbers
        // ("~8 min for 4 MB") never reconciled with measured ones. `embed` is
        // inference only (`embed_calls` says how many batches produced it);
        // `vectors` is cache probes, spill, quantize/EGR2 write and prune;
        // `total` is the command. `total - walk - embed - vectors - load -
        // open` is the `--force` wipe plus output formatting and teardown.
        println!(
            "{{\"root\":{},\"files_seen\":{},\"files_updated\":{},\"files_unchanged\":{},\"chunks\":{},\"seconds\":{:.2},\"model\":{},\"pruned\":{},\"cache_hits\":{},\"cache_misses\":{},\"cache_pruned\":{},\"embed_calls\":{},\"truncated\":{},\"timings_ms\":{{\"walk\":{},\"embed\":{},\"vectors\":{},\"embedder_load\":{},\"session_load\":{},\"tokenizer_load\":{},\"store_open\":{},\"daemon\":{},\"fallback_pages\":{},\"via_daemon\":{},\"total\":{}}},\"skipped\":{{\"binary\":{},\"too_big\":{},\"non_utf8\":{},\"failed\":{}}}}}",
            json_str(&root.display().to_string()),
            stats.seen,
            stats.updated,
            stats.unchanged,
            st.count()?,
            seconds,
            json_str(emb.model_id()),
            stats.pruned,
            cache.hits,
            cache.misses,
            cache.pruned,
            cache.embed_calls,
            // §9.8: always present, 0 on a clean run — the same zeros contract
            // as cache_hits: a consumer reads "nothing was cut" as a fact on
            // the wire instead of inferring it from an absent key.
            emb.truncated().count,
            (walk_ns / 1_000_000) as u64,
            cache.embed_ms,
            cache.vectors_ms,
            embedder_load_ms,
            load.session_load_ms,
            load.tokenizer_load_ms,
            store_open_ms,
            daemon_ms,
            fallback_pages,
            via_daemon,
            cmd_start.elapsed().as_millis() as u64,
            stats.binary,
            stats.too_big,
            stats.non_utf8,
            stats.failed
        );
    } else {
        let seconds = t_loop.elapsed().as_secs_f32();
        // §9.8: a lossy run says so on the human line too — `--allow-truncation`
        // means the caller accepted the loss, but a human who inherited the
        // index deserves to see the number that made it lossy.
        let truncated = emb.truncated().count;
        let loss = if truncated > 0 {
            format!(" | {truncated} truncated")
        } else {
            String::new()
        };
        eprintln!(
            "indexed: {} of {} files | {} | {} chunks | {:.1}s | cache {} hit / {} new | model={}{loss}",
            stats.updated + stats.unchanged,
            stats.seen,
            stats.skip_summary(),
            st.count()?,
            seconds,
            cache.hits,
            cache.misses,
            emb.model_id()
        );
        // Same split as `--json`, on stderr (stdout is untouched), silent
        // under --quiet. Without it a warm re-index reads as "0.0s" while
        // really spending half a second loading a model it did not need.
        if !super::quiet() {
            eprintln!(
                "timings: walk={} embed={} vectors={} embedder_load={} store_open={} \
                 daemon={} fallback_pages={} via_daemon={} total={}",
                (walk_ns / 1_000_000) as u64,
                cache.embed_ms,
                cache.vectors_ms,
                embedder_load_ms,
                store_open_ms,
                daemon_ms,
                fallback_pages,
                via_daemon,
                cmd_start.elapsed().as_millis() as u64
            );
        }
    }
    stats.warn_on_skips();
    Ok(())
}

/// The text of one indexable file, or `None` after counting WHY it is not one
/// (missing, over `MAX_FILE_BYTES`, binary, non-UTF-8) in `stats`.
///
/// Shared with `index_dry` on purpose: a dry run must predict the run it
/// describes, and two copies of a four-branch filter is a promise to drift —
/// the dry run would then promise chunks the real run skips.
pub(crate) fn indexable(
    path: &Path,
    stats: &mut super::FileStats,
) -> Result<Option<(String, std::fs::Metadata)>> {
    let Ok(meta) = std::fs::metadata(path) else {
        stats.failed += 1;
        return Ok(None);
    };
    if meta.len() > MAX_FILE_BYTES {
        stats.too_big += 1;
        return Ok(None);
    }
    // binary sniff: NUL in first 8KB => skip (counted)
    {
        use std::io::Read;
        let mut fh = std::fs::File::open(path).with_context(|| path.display().to_string())?;
        let mut buf = [0u8; 8192];
        let n = fh
            .read(&mut buf)
            .with_context(|| path.display().to_string())?;
        if buf[..n].contains(&0) {
            stats.binary += 1;
            return Ok(None);
        }
    }
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some((text, meta))),
        Err(_) => {
            stats.non_utf8 += 1;
            Ok(None)
        }
    }
}
