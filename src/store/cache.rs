//! The §9.1 embedding cache: cache-aware rebuild of vectors.bin, its
//! telemetry struct, and stale-row pruning.

use super::Store;
use super::vectors::{VecBatch, chunk_input, finish_vectors_file};
use crate::limits;
use anyhow::Result;
use rusqlite::Connection;
use std::io::Write;

/// Cache-aware rebuild of vectors.bin (SPEC §9.1): embed ONLY chunks whose
/// cache key has no valid row in `chunk_vectors`; serve the rest from the
/// cache. The output file is byte-identical to what the uncached rebuild
/// produces for the same DB and embedder — held by
/// `vector_file_is_byte_identical_cached_vs_uncached`.
///
/// **The key is the hash of the EXACT string handed to the embedder**
/// (`Embedder::chunk_input(path, body)`, ceremony applied), not of the raw
/// body: f2llm/gemma embed `title: <file> | text: <body>`, so the same body
/// under a different filename — or under a different `--doc-title` mode —
/// is a DIFFERENT vector. A body-keyed cache would silently serve stale
/// vectors on rename. A row is a hit only when key AND model_id AND dim all
/// match the querying run; the key alone does not encode the model, so the
/// model_id/dim columns gate every probe. Key format: full blake3 hex (64
/// chars, same convention as `chunks.hash`) of the embedded text.
///
/// Memory bound (SPEC §2.2/§3, non-negotiable): same spill pattern as the
/// uncached path. Peak RSS is O(page × dim): fp32 rows go to vectors.spill
/// page by page (never a Vec<Vec<f32>> of the corpus) and the EGR2 writer
/// streams row-by-row from the spill. The DB holds the only corpus-sized
/// persistent copy (the cache itself).
///
/// One transaction covers the page loop: cache inserts made on earlier
/// pages are visible to later pages' probes on the same connection, so a
/// corpus with duplicate embedded texts embeds each distinct text once.
/// `INSERT OR REPLACE` (not plain INSERT) because the key slot must be
/// reclaimable — a dim- or model-mismatched row occupying the key is
/// overwritten by the fresh, valid one.
///
/// `progress` receives the same `(done, total)` contract as the uncached
/// path, over the complete chunk set (cached rows count as done too).
pub fn rebuild_vectors_cached<E: crate::embedder::Embedder>(
    st: &Store,
    emb: &mut E,
    batch: usize,
    mut progress: Option<&mut dyn FnMut(usize, usize)>,
) -> Result<CacheStats> {
    let batch = batch.clamp(1, VecBatch::MAX);
    let dim = emb.dim() as usize;
    // model_id is a probe gate, not just metadata: it hashes weights AND
    // tokenizer (SPEC §5.5), so a model change never serves old vectors.
    let model_id = emb.model_id().to_string();
    // §9.8 rule 5: a vector produced from a TRUNCATED text must never be
    // written under the full text's key, or one `--allow-truncation` run
    // poisons every later clean run. The salt is empty unless that flag is in
    // effect, so no clean run's cache changes — and it rides the same
    // embedded string the key hashes, so both the probe and the insert below
    // use it by construction.
    let salt = limits::cache_salt(&model_id);
    let total = st.count()? as usize;
    let mut stats = CacheStats::default();

    let spill = st.vec_path.with_extension("spill");
    let mut scales = vec![0f32; dim];
    let mut rowids: Vec<i64> = Vec::new();
    let mut offset = 0usize;

    let tx = st.db.unchecked_transaction()?;
    // Stage split (SPEC §2.5): `embed_ms` is time inside `emb.embed_batch`
    // only, `vectors_ms` is everything else this function does — the cache
    // probes, the fp32 spill write, the SQLite cache inserts, `finish_vectors_file`
    // (quantize + EGR2 write + fsync) and the stale-row prune. One `Instant`
    // per page that has misses (≤64 chunks per page), never per chunk, so the
    // instrumentation cannot move the measurement it reports. Without this
    // split `index` had one `seconds` and "embedding" silently meant
    // embedding+cache+quantize+fsync — the number got quoted as pure model
    // time and was wrong for every reader of it.
    let mut embed_ns: u128 = 0;
    let mut embed_calls: usize = 0;
    let t_vectors = std::time::Instant::now();
    // Keys touched by THIS run — the pruning set. A cache row whose key never
    // appears here is stale (content deleted/edited, or ceremony/model
    // changed under it) and is deleted after the vector write, so the table
    // cannot grow forever. Temp table: connection-scoped, survives the
    // commit below for the prune step.
    tx.execute_batch(
        "CREATE TEMP TABLE IF NOT EXISTS cache_keys_run(key TEXT PRIMARY KEY);
         DELETE FROM cache_keys_run;",
    )?;
    {
        let mut probe = tx.prepare_cached(
            "SELECT vec FROM chunk_vectors WHERE key=?1 AND model_id=?2 AND dim=?3",
        )?;
        let mut ins = tx.prepare_cached(
            "INSERT OR REPLACE INTO chunk_vectors(key,model_id,dim,vec) VALUES (?1,?2,?3,?4)",
        )?;
        let mut mark =
            tx.prepare_cached("INSERT OR IGNORE INTO cache_keys_run(key) VALUES (?1)")?;
        let mut sf = std::fs::File::create(&spill)?;
        loop {
            let page = st.chunk_page_with_path(offset, batch)?;
            if page.is_empty() {
                break;
            }
            // Page slot plan: every row's fp32 bytes go into a per-page slot
            // (cached ones straight from the blob), misses are embedded as
            // one sub-batch (≤ page.len() ≤ batch ≤ VecBatch::MAX — held by
            // `cache_respects_batch_bound`) and fill the remaining slots.
            // The spill is then written in PAGE order: EGR2 row i must be
            // DB order i, and hits/misses interleave arbitrarily.
            let mut slots: Vec<Option<Vec<u8>>> = Vec::with_capacity(page.len());
            let mut texts: Vec<String> = Vec::new();
            let mut miss: Vec<(usize, String)> = Vec::new(); // (page index, key)
            for (idx, (id, path, body)) in page.iter().enumerate() {
                // Cache key = blake3 of the embedded text (see doc comment):
                // everything that decides the vector — body, path ceremony,
                // doc-title mode — is baked into this one string.
                let embedded = chunk_input(emb, path, body);
                // Salt the KEY, never the embedded text: the string handed to
                // the model must stay byte-identical to the clean run's (the
                // daemon/client contract and the measured vectors depend on
                // it). The salt only makes the slot unreachable by a run that
                // would embed the text in full.
                let key = blake3::hash(format!("{salt}{embedded}").as_bytes())
                    .to_hex()
                    .to_string();
                let cached: Option<Vec<u8>> = probe
                    .query_row(rusqlite::params![key, model_id, dim as i64], |r| {
                        r.get::<_, Vec<u8>>(0)
                    })
                    .map(Some)
                    .or_else(|e| match e {
                        rusqlite::Error::QueryReturnedNoRows => Ok(None),
                        _ => Err(e),
                    })?;
                mark.execute(rusqlite::params![key])?;
                rowids.push(*id);
                match cached {
                    Some(blob) => {
                        // len == dim*4 is implied by the `dim=?` predicate,
                        // but a truncated/corrupt blob must never reach the
                        // writer silently (no silent failures).
                        anyhow::ensure!(
                            blob.len() == dim * 4,
                            "chunk_vectors blob for key {key} is {} bytes, expected {} — \
                             cache corrupt; delete <root>/egr or run `egr index --force`",
                            blob.len(),
                            dim * 4
                        );
                        for i in 0..dim {
                            let b = f32::from_le_bytes(
                                blob[i * 4..i * 4 + 4].try_into().expect("sliced 4 bytes"),
                            );
                            if b.abs() > scales[i] {
                                scales[i] = b.abs();
                            }
                        }
                        stats.hits += 1;
                        slots.push(Some(blob));
                    }
                    None => {
                        stats.misses += 1;
                        miss.push((idx, key));
                        slots.push(None);
                        texts.push(embedded);
                    }
                }
            }
            if !texts.is_empty() {
                let t_embed = std::time::Instant::now();
                // §9.8: this is the call site that CAN attribute the loss —
                // the page's chunk paths are known here, so a refusal names
                // the exact file instead of "text 3 of this batch". The
                // backends only record; the policy (`error unless
                // --allow-truncation`) is enforced here, once, with `mark`
                // taken immediately before the call so `since` counts only
                // this batch.
                let since = limits::mark(&*emb);
                let vecs = emb.embed_batch(&texts)?;
                embed_ns += t_embed.elapsed().as_nanos();
                embed_calls += 1;
                let mut e = match limits::enforce(&*emb, since, None) {
                    Ok(()) => None,
                    Err(e) => Some(e),
                };
                if let Some(err) = e.as_mut() {
                    // Name the offending chunk's file: "an indexed chunk" is
                    // unactionable when the remedy (lower --chunk-max-chars, or
                    // fix that one file) is per-file.
                    //
                    // `first_row` is a row of the EMBEDDED batch (`texts`),
                    // which holds only the page's MISSES — indexing `page`
                    // with it would name a file whose chunk was a cache hit.
                    // `miss` carries each miss's page index for exactly this
                    // mapping (the zip in the write-back loop below uses it).
                    if let Some(r) = err.downcast_mut::<limits::TruncationRefusal>() {
                        r.named = miss
                            .get(r.info.first_row)
                            .and_then(|(page_idx, _)| page.get(*page_idx))
                            .map(|(_, p, _)| format!("a chunk of {p}"));
                    }
                }
                if let Some(err) = e {
                    return Err(err);
                }
                anyhow::ensure!(
                    vecs.len() == texts.len(),
                    "embedder returned {} vectors for {} texts",
                    vecs.len(),
                    texts.len()
                );
                stats.embedded += vecs.len();
                for (v, (idx, key)) in vecs.iter().zip(miss.iter()) {
                    anyhow::ensure!(
                        v.len() == dim,
                        "embedder returned a {}-dim vector, expected {dim}",
                        v.len()
                    );
                    let mut blob = Vec::with_capacity(dim * 4);
                    for i in 0..dim {
                        if v[i].abs() > scales[i] {
                            scales[i] = v[i].abs();
                        }
                        blob.extend_from_slice(&v[i].to_le_bytes());
                    }
                    ins.execute(rusqlite::params![key, model_id, dim as i64, blob])?;
                    slots[*idx] = Some(v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());
                }
            }
            // Spill the page in row order; an empty slot here is a logic
            // bug, not a runtime condition — fail loudly rather than write
            // a misaligned corpus.
            anyhow::ensure!(
                slots.iter().all(|s| s.is_some()),
                "internal error: page row left without a vector"
            );
            for s in slots.iter() {
                sf.write_all(s.as_ref().expect("slot checked above"))?;
            }
            offset += page.len();
            if let Some(cb) = progress.as_mut() {
                cb(offset, total);
            }
        }
        sf.sync_all()?;
    }
    tx.commit()?;

    // Scales cover the COMPLETE set (cached + fresh) by construction: hits
    // contributed theirs from the blobs above, misses from the fresh rows.
    finish_vectors_file(st, dim, &mut scales, rowids, &spill)?;

    // Prune stale rows: keys this run never touched (deleted/edited content,
    // or ceremony/model change). After the vector write, same run (§9.1).
    // `drop` paths do NOT prune — the cache is keyed on embedded text and a
    // dropped file's vectors should survive for a re-index.
    stats.pruned = prune_chunk_vectors(&st.db)?;
    stats.embed_ms = (embed_ns / 1_000_000) as u64;
    stats.embed_calls = embed_calls;
    // Everything after `t_vectors` is the vector-file half: cache probes, the
    // spill fsync, the SQLite inserts, the EGR2 write+fsync and the prune.
    // Subtracting inference rather than timing each of those separately keeps
    // this to two `Instant`s per call and means a slow path I did not
    // anticipate still lands in `vectors` instead of vanishing.
    stats.vectors_ms = (t_vectors.elapsed().as_millis() as u64).saturating_sub(stats.embed_ms);
    Ok(stats)
}

/// Telemetry for [`rebuild_vectors_cached`]. `hits + misses == total
/// chunks`; `embedded == misses` (every miss is embedded exactly once, in
/// this run). Kept as separate fields so a future writer that embeds a
/// subset differently cannot silently redefine `embedded`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: usize,
    pub misses: usize,
    pub embedded: usize,
    pub pruned: usize,
    /// Time spent inside `embed_batch` during this rebuild (inference only:
    /// ceremony hashing, cache probes and the spill are excluded).
    pub embed_ms: u64,
    /// Number of `embed_batch` calls this rebuild made (one per page that had
    /// misses). A run that embeds nothing reports 0 — the machine-checkable
    /// form of "warm index".
    pub embed_calls: usize,
    /// Time for the other half of the rebuild: cache probes, the fp32 spill,
    /// SQLite cache inserts, quantize + EGR2 write/fsync, and the prune.
    pub vectors_ms: u64,
}

/// Delete `chunk_vectors` rows whose key was not touched by the current
/// index run (`cache_keys_run` is filled by [`rebuild_vectors_cached`]).
/// Without this the table grows forever across edits, deletions and
/// ceremony/model changes. Returns rows removed. Errors propagate —
/// never silent (§2.5).
pub fn prune_chunk_vectors(db: &Connection) -> Result<usize> {
    Ok(db.execute(
        "DELETE FROM chunk_vectors WHERE key NOT IN (SELECT key FROM cache_keys_run)",
        [],
    )?)
}
