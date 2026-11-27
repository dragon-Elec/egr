//! `egr search`: hybrid BM25 + vector retrieval, fusion and rendering.

use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

use crate::backend::{self, Backend};
use crate::embedder::Embedder;
use crate::limits;
use crate::{search, store};

use super::{Detail, json_str};

/// Per-stage wall time for one `search` (milliseconds). Zeros are meaningful:
/// they mean the stage did not run (SPEC §2.5). One struct so the JSON and the
/// human line can never drift apart — a mismatch between them would be a bug
/// in the tool that exists to settle telemetry arguments.
#[derive(Default, Clone, Copy)]
struct StageTimings {
    embedder_load: u64,
    store_open: u64,
    query_embed: u64,
    vector_scan: u64,
    lexical: u64,
    resolve: u64,
    /// Socket work to reach the daemon: connect probe + ping + (when one had to
    /// be spawned) the readiness wait. 0 when in-process (SPEC §7.0). Embed
    /// round trips are inside `query_embed`, not here — they are inference.
    daemon: u64,
    /// Pages embedded locally after the daemon's deadline expired mid-run.
    /// 0 on a clean daemon run or in-process (SPEC §7.0 — always present, so
    /// "no page fell back" is a readable zero, like every other stage).
    fallback_pages: u64,
}

impl StageTimings {
    /// Projection into the shared no-results JSON helper (SPEC §7.4): the
    /// early-return sites have measured different prefixes of the run, and
    /// the zeros contract (§2.5) means an unmeasured stage is honestly `0`,
    /// never omitted. `session_load`/`tokenizer_load` are the backend's own
    /// split of `embedder_load` (0 when no backend was built or the load
    /// happened in the daemon's process).
    fn for_json(
        &self,
        session_load: u64,
        tokenizer_load: u64,
        via_daemon: bool,
    ) -> super::SearchTimingsForJson {
        super::SearchTimingsForJson {
            embedder_load: self.embedder_load,
            session_load,
            tokenizer_load,
            store_open: self.store_open,
            query_embed: self.query_embed,
            vector_scan: self.vector_scan,
            lexical: self.lexical,
            daemon: self.daemon,
            fallback_pages: self.fallback_pages,
            via_daemon,
        }
    }

    /// Human telemetry: stderr only, so stdout stays exactly the result list;
    /// silent under --quiet (`EGR_QUIET`, set by the flag) and skipped in
    /// `--json` runs, where the same numbers are inside the object instead.
    fn emit_human(&self, total_ms: u64, via_daemon: bool) {
        if super::quiet() {
            return;
        }
        eprintln!(
            "timings: embedder_load={} store_open={} query_embed={} vector_scan={} \
             lexical={} resolve={} daemon={} fallback_pages={} via_daemon={via_daemon} total={total_ms}",
            self.embedder_load,
            self.store_open,
            self.query_embed,
            self.vector_scan,
            self.lexical,
            self.resolve,
            self.daemon,
            self.fallback_pages
        );
    }
}

/// Fusion weights are config values (SPEC §5/§6); these env overrides are the
/// pre-config-file diagnostics used by the probe harness ablations. An
/// over-fetching lexical leg on a small corpus returns a hit for almost any
/// query, so equal-weight RRF can rank BM25 noise above a genuine vector match
/// — the weight is what keeps the vector leg authoritative.
fn weight(name: &str, default: f32) -> f32 {
    // An unset variable is the default, not a failure; a SET but unparseable
    // value falls back to the default too (the config layer already clamped
    // and validated the flag path, so this only guards a hand-edited env).
    let raw = match std::env::var(name) {
        Ok(v) => v,
        Err(std::env::VarError::NotPresent) => return default,
        Err(std::env::VarError::NotUnicode(_)) => {
            // Non-UTF-8 is not silently ignored as "unset" — say so, because
            // the value the caller meant is unreachable and the default is a
            // different search than they asked for.
            eprintln!("warning: {name} is not valid UTF-8 — using default {default}");
            return default;
        }
    };
    match raw.parse::<f32>() {
        Ok(v) => v.clamp(0.0, 4.0),
        Err(_) => {
            eprintln!("warning: {name}={raw:?} is not a number — using default {default}");
            default
        }
    }
}

pub fn cmd_search(
    root: &Path,
    query: &str,
    path_filter: Option<&str>,
    k_in: usize,
    detail: Detail,
    per_file: usize,
    json: bool,
) -> Result<()> {
    // ---- stage timings (SPEC §2.5) --------------------------------------
    // One `Instant` per stage, all outside hot loops (the mmap scan has its
    // own timer around the call, not per row). The point of the zeros is
    // proof, not precision: a lexical-only run must report
    // `embedder_load=0 query_embed=0 vector_scan=0` so "the model did not
    // load" is machine-checkable rather than inferred from a total.
    //
    // `total` covers THIS function only. Process start, clap parsing, config
    // load and `cfg.apply()` happen in `main` before dispatch and are not in
    // it — say so in the docs instead of inflating a stage to hide them.
    let t_total = std::time::Instant::now();
    let mut timings = StageTimings::default();

    let k = k_in.clamp(1, 100);
    if k != k_in {
        eprintln!("warning: k clamped {k_in} -> {k}");
    }
    // A query with no searchable content is a caller bug, not a search. The
    // embedding still produces *a* vector and RRF still ranks something, so
    // this used to return two arbitrary files at rank 1-2 with a confident
    // score — the worst failure shape for an agent (silent nonsense beats a
    // loud error never). Reject before touching the index.
    if query.trim().is_empty() {
        bail!("empty query — provide search terms");
    }
    // Weights FIRST, before any backend exists. `main.rs` runs `cfg.apply()`
    // (which writes EGR_VECTOR_WEIGHT / EGR_LEXICAL_WEIGHT) before dispatching
    // here, so they are already resolved. Reading them late meant
    // `--vector-weight 0` still paid the whole vector path — 300 MB model
    // load, a query embedding and a full scan — and then `rrf_weighted`
    // discarded all of it (measured 0.52-0.72 s vs 0.47 ms for the same
    // query in FTS5 directly). A weight of zero means the leg does not exist,
    // so its work must not run.
    let vec_w = weight("EGR_VECTOR_WEIGHT", 1.0);
    let lex_w = weight("EGR_LEXICAL_WEIGHT", 1.0);
    let want_vec = vec_w > 0.0;
    let want_lex = lex_w > 0.0;
    if !want_vec && !want_lex {
        // Both legs weighted out: no combination of the index can answer.
        // Say so instead of paying for a search whose result is discarded.
        bail!("--vector-weight and --lexical-weight are both 0 — nothing can match");
    }
    if want_vec && store::fts_query(query).is_empty() {
        // No lexical tokens at all (emoji, pure symbols, punctuation soup).
        // The vector leg can still legitimately match emoji/symbolic text,
        // so this is allowed — but the caller should know the keyword leg is
        // out of the picture rather than wonder why recall looks odd.
        // (Only when a vector leg exists; with `--vector-weight 0` the same
        // query simply has no way to match and returns `no results` below.)
        eprintln!("note: query {query:?} has no keyword tokens — searching by meaning only");
    }
    // A read must never create state. `Store::open` does create_dir_all, so a
    // mistyped or not-yet-indexed root used to leave an empty `<root>/egr/`
    // behind — after which `status` claimed `indexed: true` with 0 chunks.
    // Check for the DB first and fail before touching the filesystem.
    if !root.join("egr").join("index.db").is_file() {
        bail!(
            "not indexed: {} — run `egr index <path>` first",
            root.display()
        );
    }
    // Two ways to reach the same Store, chosen by whether a backend is needed:
    //   vector leg on  -> `Store::open`, which needs model_id/dim for the swap
    //                     gate;
    //   vector leg off -> `Store::open_existing`, the backend-free read path
    //                     `status`/`drop` use. No model is built at all, which
    //                     is the entire point of the flag.
    let mut emb: Option<Backend> = if want_vec {
        // SPEC §7.0: daemon if one will serve us, in-process otherwise. The
        // choice is invisible below this line — `Backend` is an `Embedder`,
        // so chunking, cache keys, fusion and ranking are one code path.
        // On the remote path `embedder_load` is 0 because the load happened
        // in another process, and `daemon` carries the socket cost.
        //
        // The runtime comes from the INDEX, not the environment alone: a query
        // vector must live in the same space as the rows it is scored against,
        // so an explicit pin that contradicts the recorded runtime refuses here
        // (`RuntimeMismatch`, naming both and both fixes).
        let runtime = super::runtime::existing(root)?;
        let built = backend::select(None, runtime)?;
        // `load_ms()` is the constructor's own measurement (0 when remote).
        // `daemon` is filled in AFTER the embedding work, because the socket
        // round-trip counter keeps accumulating — see `Backend::daemon_ms`.
        timings.embedder_load = built.load_ms();
        Some(built)
    } else {
        None
    };
    let t_store = std::time::Instant::now();
    let st = match &mut emb {
        Some(e) => store::Store::open(root, e.model_id(), e.dim())?,
        None => store::Store::open_existing(root)?.ok_or_else(|| {
            anyhow::anyhow!(
                "not indexed: {} — run `egr index <path>` first",
                root.display()
            )
        })?,
    };
    timings.store_open = t_store.elapsed().as_millis() as u64;
    let db_count = st.count()?;
    if db_count == 0 {
        bail!("index empty — run `egr index <path>` first");
    }
    // Query-task provenance (the search-time half of the ceremony-identity
    // fix): `--query-task` is query-side ceremony only, so a task different
    // from the one recorded at index time does NOT invalidate the index —
    // but it changes the query embedding, and for asymmetric models a
    // task/query mismatch measurably degrades recall. The warning (not an
    // error: mixed use is legitimate, only silently degraded recall is
    // not) is the whole point — the mismatch was previously invisible.
    // Rows absent (old index) are "unknown", and "unknown" is not a
    // mismatch: there is nothing recorded to contradict.
    {
        let idx_task = st.get_meta("query_task")?;
        let run_task =
            std::env::var("EGR_QUERY_TASK").unwrap_or_else(|_| "code retrieval".to_string());
        if let Some(t) = idx_task {
            if t != run_task {
                eprintln!(
                    "warning: query task {run_task:?} differs from the index's \
                     recorded {t:?} — the index was embedded under that task; mixed \
                     use is allowed but may change recall"
                );
            }
        }
    }
    // N2: consistency check — search must not run on a stale/broken vector file.
    // `read_meta` reads the EGR2 header only, so this works without a backend.
    let vec_meta = store::read_meta(&st.vec_path)
        .with_context(|| "vectors.bin missing or unreadable — rerun `egr index` to rebuild")?;
    if vec_meta.count as u64 != db_count {
        bail!(
            "index inconsistent: DB has {db_count} chunks, vector file has {} — rerun `egr index`",
            vec_meta.count
        );
    }

    // Vector leg query embedding. Only the vector leg can use it, and building
    // it is the expensive half of a cold search, so `None` here (weight 0) is
    // what makes lexical-only search ~2 ms instead of ~700 ms.
    let t_query = std::time::Instant::now();
    let qvec: Option<Vec<f32>> = match &mut emb {
        Some(e) => {
            // §9.8: a query cut by the token cap searches for a DIFFERENT
            // thing than the caller typed, and the result would look like a
            // confident answer. There is no chunk path to name here — the
            // label says "the query", which is exactly what the caller sent.
            // `since` is taken immediately before the call so only this
            // embed's loss counts.
            let since = limits::mark(&*e);
            let mut q = e.embed_batch(&[e.query_input(query)])?[0].clone();
            limits::enforce(&*e, since, Some("the query".to_string()))?;
            // Unit-normalize the query ONCE so the scan's dot/norm is a true
            // cosine (the emitted `cosine` field is only comparable across
            // hits if the query side has norm 1; rows are normalized per-scan
            // already). One sqrt, one time.
            let qn = q.iter().map(|v| v * v).sum::<f32>().sqrt();
            if qn > 0.0 {
                for v in q.iter_mut() {
                    *v /= qn;
                }
            }
            Some(q)
        }
        None => None,
    };
    if qvec.is_some() {
        // Ceremony (query_input) + tokenize + ONE inference, which is exactly
        // the "3 ms query" number the docs quote. Zero on the lexical-only
        // path, and the zero is the proof the model was not touched.
        timings.query_embed = t_query.elapsed().as_millis() as u64;
        // Socket cost for this invocation (connect/ping/spawn + the embed round
        // trips just made). Read here, after the last request, so the number is
        // complete; 0 on the in-process path.
        timings.daemon = emb.as_ref().map(|b| b.daemon_ms()).unwrap_or(0);
        // Pages that fell back mid-run — always 0 on a search (its one page
        // either came back or the run rebuilt locally), but emitted anyway:
        // same rule, same key set, as every stage.
        timings.fallback_pages = emb.as_ref().map(|b| b.fallback_pages()).unwrap_or(0);
    }

    // scope: allowed chunk ids when --path given (applies to BOTH legs)
    // T6: resolve --path against --root (root.join for relative paths).
    // S8: a vanished --path scopes to empty (with a warning), never an error.
    let scope: Option<String> = match path_filter {
        Some(p) => {
            let cand = if Path::new(p).is_absolute() {
                Path::new(p).to_path_buf()
            } else {
                root.join(p)
            };
            // normalize components (drop ./ etc.)
            let mut norm = PathBuf::new();
            for c in cand.components() {
                norm.push(c);
            }
            match std::fs::canonicalize(&norm) {
                Ok(abs) => Some(abs.display().to_string()),
                Err(_) => {
                    eprintln!("warning: --path {p} not accessible — returning no results");
                    // SPEC §7.4: in --json mode a no-result run is the success
                    // shape with `results: []` — the bare text `no results` is
                    // human output only, and a `JSON.parse(stdout)` caller
                    // hit a SyntaxError on exit 0 here before v0.7.1.
                    let load = emb.as_ref().map(|b| b.load()).unwrap_or_default();
                    let via = emb.as_ref().map(|b| b.via_daemon()).unwrap_or(false);
                    if json {
                        println!(
                            "{}",
                            super::json_no_results(
                                query,
                                k,
                                &timings.for_json(
                                    load.session_load_ms,
                                    load.tokenizer_load_ms,
                                    via
                                ),
                                t_total.elapsed().as_millis() as u64,
                            )
                        );
                    } else {
                        println!("no results");
                        timings.emit_human(t_total.elapsed().as_millis() as u64, via);
                    }
                    return Ok(());
                }
            }
        }
        None => None,
    };
    let allowed: Option<std::collections::HashSet<i64>> = match &scope {
        Some(abs) => Some(st.ids_under_scope(abs)?.into_iter().collect()),
        None => None,
    };

    // T3/T7: scope-aware scan (O(in-scope)) instead of full scan+filter.
    // `vec_hits` stays empty when the leg is weighted out; `rrf_weighted` gave
    // the same result for a 0 weight, but only after the scan had been paid for.
    let mut vec_hits: Vec<(i64, f32)> = Vec::new();
    if let Some(qvec) = &qvec {
        let t = std::time::Instant::now();
        let vi = search::VectorIndex::open(&st.vec_path)?;
        let fetch = (k * 4).min(vec_meta.count as usize).max(1);
        vec_hits = match &allowed {
            Some(set) => vi.scan_scoped(qvec, fetch, set)?,
            None => vi.scan(qvec, fetch)?,
        };
        timings.vector_scan = t.elapsed().as_millis() as u64;
    }

    // §9.7: sanitize into quoted prefix tokens so punctuation cannot become
    // FTS5 syntax. A query with no word characters skips the lexical leg rather
    // than erroring; `--lexical-weight 0` skips it because its rows would be
    // discarded by `rrf_weighted` anyway.
    let fts_hits: Vec<(i64, f32)> = if want_lex {
        let t = std::time::Instant::now();
        let hits = search::lexical_hits(&st.db, &store::fts_query(query), scope.as_deref(), k * 4)?;
        timings.lexical = t.elapsed().as_millis() as u64;
        hits
    } else {
        Vec::new()
    };

    let fused = search::rrf_weighted(&vec_hits, &fts_hits, k, vec_w, lex_w);
    if fused.is_empty() {
        // SPEC §7.4: human mode prints the literal `no results` (documented,
        // useful, and special-cased by the MCP layer pre-0.7.1); --json mode
        // emits the documented success shape with `results: []` so a
        // JSON.parse caller cannot hit a SyntaxError on exit 0. Human
        // telemetry still goes to stderr — a no-result run is exactly when
        // "which stage cost what" is asked.
        let load = emb.as_ref().map(|b| b.load()).unwrap_or_default();
        let via = emb.as_ref().map(|b| b.via_daemon()).unwrap_or(false);
        if json {
            println!(
                "{}",
                super::json_no_results(
                    query,
                    k,
                    &timings.for_json(load.session_load_ms, load.tokenizer_load_ms, via),
                    t_total.elapsed().as_millis() as u64,
                )
            );
        } else {
            println!("no results");
            timings.emit_human(t_total.elapsed().as_millis() as u64, via);
        }
        return Ok(());
    }
    // Post-fusion per-file diversity cap: cap ≤N per path, backfill overflow
    // in rank order (no recall loss — only reordering). Needs paths BEFORE
    // trimming, so resolve the full fused list once.
    let all_ids: Vec<i64> = fused.iter().map(|h| h.id).collect();
    let t_resolve = std::time::Instant::now();
    let all_resolved = st.resolve(&all_ids)?; // (M2) errors propagate
    let path_of: std::collections::HashMap<i64, String> = all_resolved
        .iter()
        .map(|rc| (rc.id, rc.path.clone()))
        .collect();
    let (kept, suppressed_same_file) =
        search::per_file_cap(&fused, |id| path_of.get(&id).cloned(), per_file);
    // Emit in the cap-selected order; `resolved` follows the same order.
    let ids: Vec<i64> = kept.iter().map(|h| h.id).collect();
    let resolved = st.resolve(&ids)?;
    // Body reads belong to `resolve`, not to rendering (SPEC §2.5): the stage
    // is "turn chunk ids into printable rows", which is why the per-file cap's
    // HashMap lookups sit in it too — they are in-memory, not I/O. Reading
    // bodies here also means a missing body fails BEFORE the first result line
    // is printed, instead of after half the output — same work, better failure
    // shape. `paths` (the default) reads nothing, which is why it is cheap.
    let bodies: std::collections::HashMap<i64, String> = if detail == Detail::Paths {
        std::collections::HashMap::new()
    } else {
        let mut m = std::collections::HashMap::with_capacity(resolved.len());
        for rc in resolved.iter() {
            m.insert(rc.id, st.chunk_body(rc.id)?);
        }
        m
    };
    timings.resolve = t_resolve.elapsed().as_millis() as u64;
    // Read after all mutable borrows of `emb` are done. `load` is the
    // in-process session/tokenizer split (zeros when a daemon served us, same
    // rule as `embedder_load` — the load happened in another process).
    let load = emb.as_ref().map(|b| b.load()).unwrap_or_default();
    let via_daemon = emb.as_ref().map(|b| b.via_daemon()).unwrap_or(false);
    let total_ms = t_total.elapsed().as_millis() as u64;
    // Leg evidence: 1-based rank within each leg (or None), plus the raw leg
    // scores. RRF throws this away; an agent needs it because `rrf` alone is
    // ANTI-correlated for single-leg hits (rank-1 vector-only = 1/61 = 0.0164
    // ranks below a rank-8 both-legs = 2/68 = 0.0294).
    // 1-based per-leg ranks live in FusedHit; the raw per-leg scores feed the
    // emitted `cosine`/`bm25` fields.
    let vec_score: std::collections::HashMap<i64, f32> = vec_hits.iter().copied().collect();
    let lex_score: std::collections::HashMap<i64, f32> = fts_hits.iter().copied().collect();
    // Query tokens for snippet centring (same tokenization as the FTS leg).
    let tokens = store::fts_tokens(query);
    // Freshness: one `stat` per DISTINCT path, compared against the mtime/size
    // the index recorded on the chunk row. Emitted at every `--detail` level,
    // including `paths` — "is this line still there" decides whether a `paths`
    // hit is worth reading at all, and it is what makes a hit quotable without
    // opening the file.
    //
    // Scoped to what SHIPS: the stat is taken inside each emit loop, from the
    // one row being emitted. Today `resolved` already equals the emitted set
    // (`rrf_weighted` truncates to k and `per_file_cap` backfills rather than
    // drops, so len == k), so this costs the same as a pre-pass would — but it
    // keeps "one stat per emitted hit" true by construction instead of by an
    // invariant held in two other modules. `StatCache` memoises per path, so
    // `--per-file 3` (one file at three ranks) is still one syscall.
    //
    // Constraint #7 (a read never creates state): this only READS. Nothing here
    // touches `<root>/egr/`; the index was already opened above, and that open
    // refuses an unindexed root before this line.
    //
    // Cost: a warm stat measured 1.25 us on this box (62 files x 200 rounds),
    // so the CLI's worst case (`--detail paths --k 100`, 100 distinct files) is
    // 0.13 ms against a run in tens of ms.
    let mut stat_cache = crate::freshness::StatCache::new();
    if json {
        // Machine output: one object, no prose. `rrf` is fusion bookkeeping
        // (DO NOT THRESHOLD — a rank-1 single-leg hit scores below a rank-8
        // both-legs hit by construction); judge hits on `legs`/`cosine`/`bm25`
        // instead. `body` only with --detail full (≤2000 chars per hit;
        // ~5K tokens at k=10); `match` (160-char line) with --detail snippet.
        let mut out = String::from("{\"query\":");
        out.push_str(&json_str(query));
        out.push_str(",\"k\":");
        out.push_str(&k.to_string());
        let files: std::collections::HashSet<&String> =
            resolved.iter().map(|rc| &rc.path).collect();
        out.push_str(",\"files\":");
        out.push_str(&files.len().to_string());
        out.push_str(",\"suppressed_same_file\":");
        out.push_str(&suppressed_same_file.to_string());
        out.push_str(",\"results\":[");
        for (rank, rc) in resolved.iter().enumerate() {
            let id = &rc.id;
            let path = &rc.path;
            let line = &rc.start_line;
            let line_end = &rc.end_line;
            let h = &kept[rank];
            if rank > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"rank\":{},\"path\":{},\"line\":{},\"line_end\":{}",
                rank + 1,
                json_str(path),
                line,
                line_end
            ));
            // Freshness travels on EVERY hit at EVERY detail level: `stale` is
            // the verdict, `indexed_mtime` the DB value it was judged against
            // (unix seconds). Both are additive keys — a client that ignores
            // them sees the pre-0.9 shape exactly.
            let fr = stat_cache.check(&rc.path, rc.mtime, rc.size);
            out.push_str(&format!(
                ",\"stale\":\"{}\",\"indexed_mtime\":{}",
                fr.stale.as_str(),
                fr.indexed_mtime
            ));
            // legs: 1-based per-leg rank, null when that leg missed the chunk.
            match (h.leg_vec, h.leg_lex) {
                (Some(v), Some(l)) => {
                    out.push_str(&format!(",\"legs\":{{\"vector\":{},\"lexical\":{}}}", v, l))
                }
                (Some(v), None) => {
                    out.push_str(&format!(",\"legs\":{{\"vector\":{},\"lexical\":null}}", v))
                }
                (None, Some(l)) => {
                    out.push_str(&format!(",\"legs\":{{\"vector\":null,\"lexical\":{}}}", l))
                }
                (None, None) => out.push_str(",\"legs\":{\"vector\":null,\"lexical\":null}"),
            }
            match (h.leg_vec, vec_score.get(id)) {
                // Report a leg's score only when the leg actually participated
                // in fusion (weight > 0): --vector-weight 0 means "no vector
                // leg", so a non-null cosine beside legs.vector=null would be
                // a contradiction on the wire.
                (Some(_), Some(s)) => out.push_str(&format!(",\"cosine\":{:.4}", s)),
                _ => out.push_str(",\"cosine\":null"),
            }
            match (h.leg_lex, lex_score.get(id)) {
                (Some(_), Some(s)) => out.push_str(&format!(",\"bm25\":{:.4}", s)),
                _ => out.push_str(",\"bm25\":null"),
            }
            out.push_str(&format!(",\"rrf\":{:.6}", h.rrf));
            match detail {
                Detail::Snippet => {
                    let body = bodies
                        .get(id)
                        .ok_or_else(|| anyhow::anyhow!("internal: body for chunk {id} not read"))?;
                    let m = if h.leg_lex.is_some() {
                        search::lexical_snippet(body, *line, &tokens)
                    } else {
                        search::preview_snippet(body, *line)
                    };
                    // `quote` is the verbatim source line (byte-for-byte,
                    // capped at 200 chars) so a hit can be quoted without
                    // reading the file; `text` above is a rendering and is
                    // unchanged. null when no honest line exists (preview).
                    // `quote_truncated` reports the cap instead of embedding
                    // an ellipsis inside the quote itself.
                    let q = match &m.quote {
                        Some(s) => json_str(s),
                        None => "null".to_string(),
                    };
                    out.push_str(&format!(
                        ",\"match\":{{\"line\":{},\"text\":{},\"synthetic\":{},\"locator\":\"{}\",\"quote\":{},\"quote_truncated\":{}}}",
                        m.line,
                        json_str(&m.text),
                        m.synthetic(),
                        m.locator.as_str(),
                        q,
                        m.quote_truncated
                    ));
                }
                Detail::Full => {
                    let body = bodies
                        .get(id)
                        .ok_or_else(|| anyhow::anyhow!("internal: body for chunk {id} not read"))?;
                    out.push_str(",\"body\":");
                    out.push_str(&json_str(body));
                }
                Detail::Paths => {}
            }
            out.push('}');
        }
        out.push_str("]");
        // Machine-checkable stage split (SPEC §2.5). Always present, zeros
        // where the leg was elided, so "the model did not load" and "FTS did
        // not run" are facts on the wire rather than deductions.
        out.push_str(&format!(
            ",\"timings_ms\":{{\"embedder_load\":{},\"session_load\":{},\"tokenizer_load\":{},\"store_open\":{},\"query_embed\":{},\"vector_scan\":{},\"lexical\":{},\"resolve\":{},\"daemon\":{},\"fallback_pages\":{},\"via_daemon\":{},\"total\":{}}}",
            timings.embedder_load,
            load.session_load_ms,
            load.tokenizer_load_ms,
            timings.store_open,
            timings.query_embed,
            timings.vector_scan,
            timings.lexical,
            timings.resolve,
            timings.daemon,
            timings.fallback_pages,
            via_daemon,
            total_ms
        ));
        out.push('}');
        println!("{out}");
        return Ok(());
    }
    for (rank, rc) in resolved.iter().enumerate() {
        let id = &rc.id;
        let path = &rc.path;
        let line = &rc.start_line;
        let line_end = &rc.end_line;
        let h = &kept[rank];
        println!(
            "{:>2}. {:>5.3} {}:{}-{}",
            rank + 1,
            h.rrf,
            path,
            line,
            line_end
        );
        // Human mode marks only the NON-fresh case. A `fresh` tag on every hit
        // is telemetry and lives in the JSON; a changed/deleted/unknown file is
        // the weird path and belongs where a human reads it. Suppressed by
        // --quiet like every other debug line (stderr chatter, AGENTS.md).
        // One stat per emitted row — the verdict is needed to decide whether to
        // print at all, so this arm stats exactly like the JSON arm does.
        let fr = stat_cache.check(&rc.path, rc.mtime, rc.size);
        if fr.stale != crate::freshness::Stale::Fresh && !super::quiet() {
            println!("    stale: {}", fr.stale.as_str());
        }
        match detail {
            Detail::Full => {
                let body = bodies
                    .get(id)
                    .ok_or_else(|| anyhow::anyhow!("internal: body for chunk {id} not read"))?;
                for body_line in body.lines().take(12) {
                    println!("    | {body_line}");
                }
            }
            Detail::Snippet => {
                let body = bodies
                    .get(id)
                    .ok_or_else(|| anyhow::anyhow!("internal: body for chunk {id} not read"))?;
                let m = if h.leg_lex.is_some() {
                    search::lexical_snippet(body, *line, &tokens)
                } else {
                    search::preview_snippet(body, *line)
                };
                let tag = if m.synthetic() { "~" } else { ">" };
                println!("    {tag} {}: {}", m.line, m.text);
            }
            Detail::Paths => {}
        }
    }
    // Human telemetry, stderr only (stdout stays exactly the result list), and
    // silent under --quiet. Same numbers as the JSON, one line. Unreachable in
    // --json mode: that branch returns above with the split inside the object.
    timings.emit_human(total_ms, via_daemon);
    Ok(())
}
