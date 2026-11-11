//! `egr search`: hybrid BM25 + vector retrieval, fusion and rendering.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

use crate::embedder::Embedder;
use crate::{embedder, search, store};

use super::{json_str, Detail};

pub(crate) fn cmd_search(
    root: &Path,
    query: &str,
    path_filter: Option<&str>,
    k_in: usize,
    detail: Detail,
    per_file: usize,
    json: bool,
) -> Result<()> {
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
    if store::fts_query(query).is_empty() {
        // No lexical tokens at all (emoji, pure symbols, punctuation soup).
        // The vector leg can still legitimately match emoji/symbolic text,
        // so this is allowed — but the caller should know the keyword leg is
        // out of the picture rather than wonder why recall looks odd.
        eprintln!(
            "note: query {query:?} has no keyword tokens — searching by meaning only"
        );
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
    let mut emb = embedder::build_embedder()?;
    let st = store::Store::open(root, emb.model_id(), emb.dim())?;
    let db_count = st.count()?;
    if db_count == 0 {
        bail!("index empty — run `egr index <path>` first");
    }
    // N2: consistency check — search must not run on a stale/broken vector file
    let vec_meta = store::read_meta(&st.vec_path)
        .with_context(|| "vectors.bin missing or unreadable — rerun `egr index` to rebuild")?;
    if vec_meta.count as u64 != db_count {
        bail!(
            "index inconsistent: DB has {db_count} chunks, vector file has {} — rerun `egr index`",
            vec_meta.count
        );
    }

    let mut qvec = emb.embed_batch(&[emb.query_input(query)])?[0].clone();
    // Unit-normalize the query ONCE so the scan's dot/norm is a true cosine
    // (the emitted `cosine` field is only comparable across hits if the query
    // side has norm 1; rows are normalized per-scan already). One sqrt, one time.
    let qn = qvec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if qn > 0.0 {
        for v in qvec.iter_mut() {
            *v /= qn;
        }
    }
    let vi = search::VectorIndex::open(&st.vec_path)?;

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
                    println!("no results");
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
    let fetch = (k * 4).min(vec_meta.count as usize).max(1);
    let vec_hits: Vec<(i64, f32)> = match &allowed {
        Some(set) => vi.scan_scoped(&qvec, fetch, set)?,
        None => vi.scan(&qvec, fetch)?,
    };

    let mut fts_hits: Vec<(i64, f32)> = Vec::new();
    // §9.7: sanitize into quoted tokens so punctuation cannot become FTS5
    // syntax. A query with no word characters skips the lexical leg rather
    // than erroring.
    let fts_match = store::fts_query(query);
    if !fts_match.is_empty() {
        // S2+S3+R4: scope in the WHERE clause. Dir-exact-or-child via
        // `path = ?2 OR path LIKE ?3 ESCAPE '~'` with ?3 = escaped(scope)+"/%".
        let (sql, params_dyn): (String, Vec<Box<dyn rusqlite::ToSql>>) = match &scope {
            Some(abs) => {
                let sql = String::from(
                    "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts \
                     JOIN chunks c ON c.id = chunks_fts.rowid \
                     WHERE chunks_fts MATCH ?1 \
                     AND (c.path = ?2 OR c.path LIKE ?3 ESCAPE '~') \
                     ORDER BY rank LIMIT ?4",
                );
                (
                    sql,
                    vec![
                        Box::new(fts_match.clone()),
                        Box::new(abs.clone()),
                        Box::new(format!("{}{}", store::escape_like(abs), "/%")),
                        Box::new((k * 4) as i64),
                    ],
                )
            }
            None => (
                String::from(
                    "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts \
                     JOIN chunks c ON c.id = chunks_fts.rowid \
                     WHERE chunks_fts MATCH ?1 ORDER BY rank LIMIT ?2",
                ),
                vec![
                    Box::new(fts_match.clone()),
                    Box::new((k * 4) as i64),
                ],
            ),
        };
        let mut stmt = st.db.prepare(&sql)?;
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            params_dyn.iter().map(|b| b.as_ref()).collect();
        let rows: Vec<rusqlite::Result<(i64, f32)>> = stmt
            .query_map(param_refs.as_slice(), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f32>(1)?))
            })?
            .collect();
        for row in rows {
            fts_hits.push(row?); // propagate SQL errors (M1)
        }
    }

    // Fusion weights are config values (SPEC §5/§6); these env overrides are
    // the pre-config-file diagnostics used by the probe harness ablations.
    // An over-fetching lexical leg on a small corpus returns a hit for almost
    // any query, so equal-weight RRF can rank BM25 noise above a genuine
    // vector match — the weight is what keeps the vector leg authoritative.
    let weight = |name: &str, default: f32| -> f32 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(default)
            .clamp(0.0, 4.0)
    };
    let vec_w = weight("EGR_VECTOR_WEIGHT", 1.0);
    let lex_w = weight("EGR_LEXICAL_WEIGHT", 1.0);
    let fused = search::rrf_weighted(&vec_hits, &fts_hits, k, vec_w, lex_w);
    if fused.is_empty() {
        println!("no results");
        return Ok(());
    }
    // Post-fusion per-file diversity cap: cap ≤N per path, backfill overflow
    // in rank order (no recall loss — only reordering). Needs paths BEFORE
    // trimming, so resolve the full fused list once.
    let all_ids: Vec<i64> = fused.iter().map(|h| h.id).collect();
    let all_resolved = st.resolve(&all_ids)?; // (M2) errors propagate
    let path_of: std::collections::HashMap<i64, String> = all_resolved
        .iter()
        .map(|(id, p, _, _)| (*id, p.clone()))
        .collect();
    let (kept, suppressed_same_file) =
        search::per_file_cap(&fused, |id| path_of.get(&id).cloned(), per_file);
    // Emit in the cap-selected order; `resolved` follows the same order.
    let ids: Vec<i64> = kept.iter().map(|h| h.id).collect();
    let resolved = st.resolve(&ids)?;
    // Leg evidence: 1-based rank within each leg (or None), plus the raw leg
    // scores. RRF throws this away; an agent needs it because `rrf` alone is
    // ANTI-correlated for single-leg hits (rank-1 vector-only = 1/61 = 0.0164
    // ranks below a rank-8 both-legs = 2/68 = 0.0294).
    // 1-based per-leg ranks live in FusedHit; the raw per-leg scores feed the
    // emitted `cosine`/`bm25` fields.
    let vec_score: std::collections::HashMap<i64, f32> =
        vec_hits.iter().copied().collect();
    let lex_score: std::collections::HashMap<i64, f32> =
        fts_hits.iter().copied().collect();
    // Query tokens for snippet centring (same tokenization as the FTS leg).
    let tokens = store::fts_tokens(query);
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
            resolved.iter().map(|rc| &rc.1).collect();
        out.push_str(",\"files\":");
        out.push_str(&files.len().to_string());
        out.push_str(",\"suppressed_same_file\":");
        out.push_str(&suppressed_same_file.to_string());
        out.push_str(",\"results\":[");
        for (rank, rc) in resolved.iter().enumerate() {
            let (id, path, line, line_end) = rc;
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
            // legs: 1-based per-leg rank, null when that leg missed the chunk.
            match (h.leg_vec, h.leg_lex) {
                (Some(v), Some(l)) => out.push_str(&format!(
                    ",\"legs\":{{\"vector\":{},\"lexical\":{}}}",
                    v, l
                )),
                (Some(v), None) => out.push_str(&format!(
                    ",\"legs\":{{\"vector\":{},\"lexical\":null}}",
                    v
                )),
                (None, Some(l)) => out.push_str(&format!(
                    ",\"legs\":{{\"vector\":null,\"lexical\":{}}}",
                    l
                )),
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
                    let body = st.chunk_body(*id)?;
                    let m = if h.leg_lex.is_some() {
                        search::lexical_snippet(&body, *line, &tokens)
                    } else {
                        search::preview_snippet(&body, *line)
                    };
                    out.push_str(&format!(
                        ",\"match\":{{\"line\":{},\"text\":{},\"synthetic\":{}}}",
                        m.line,
                        json_str(&m.text),
                        m.synthetic
                    ));
                }
                Detail::Full => {
                    let body = st.chunk_body(*id)?;
                    out.push_str(",\"body\":");
                    out.push_str(&json_str(&body));
                }
                Detail::Paths => {}
            }
            out.push('}');
        }
        out.push_str("]}");
        println!("{out}");
        return Ok(());
    }
    for (rank, rc) in resolved.iter().enumerate() {
        let (id, path, line, line_end) = rc;
        let h = &kept[rank];
        println!(
            "{:>2}. {:>5.3} {}:{}-{}",
            rank + 1,
            h.rrf,
            path,
            line,
            line_end
        );
        match detail {
            Detail::Full => {
                let body = st.chunk_body(*id)?;
                for body_line in body.lines().take(12) {
                    println!("    | {body_line}");
                }
            }
            Detail::Snippet => {
                let body = st.chunk_body(*id)?;
                let m = if h.leg_lex.is_some() {
                    search::lexical_snippet(&body, *line, &tokens)
                } else {
                    search::preview_snippet(&body, *line)
                };
                let tag = if m.synthetic { "~" } else { ">" };
                println!("    {tag} {}: {}", m.line, m.text);
            }
            Detail::Paths => {}
        }
    }
    Ok(())
}
