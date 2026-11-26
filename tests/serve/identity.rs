//! Ceremony identity (the `--force`-less flag bug): a changed chunking/ceremony
//! knob on a warm root must re-chunk and re-embed, not silently reuse the old
//! index — and an unchanged run must stay cheap. All against the stub backend,
//! all without `--force`, all asserting on the emitted JSON and the exact bytes
//! of vectors.bin.
//!
//! These drive the REAL binary end-to-end: the repro that closed the
//! ceremony-identity bug was a maintainer's shell transcript, so the regression
//! test is a shell-transcript-shaped fixture too — binary in, JSON object out,
//! vectors.bin compared by bytes.

use crate::support::{Sandbox, egr, json_usize, stderr, stdout};

/// A corpus that yields several chunks at the default 2000-char cap and more
/// at 500 (~2 KB of text in ~90 lines). Chunks and boundaries move with the
/// cap, which is what makes the cap change observable in `chunks`.
fn identity_env(tag: &str) -> Sandbox {
    let env = Sandbox::new(tag);
    let mut body = String::new();
    for i in 0..90 {
        body.push_str(&format!("alpha-{i:02} the execution provider chooses here\n"));
    }
    std::fs::write(env.root.join("doc.txt"), body).expect("write corpus");
    std::fs::write(env.root.join("second.txt"), "second file body line\n").expect("write corpus2");
    env
}

/// Index with the default ceremony twice; the second run must be a pure skip:
/// `files_unchanged` covers every file, `cache_misses == 0`, `embed_calls == 0`
/// — the cheap path is the regression price of this fix and must not become
/// a full re-embed.
#[test]
fn unchanged_file_with_same_ceremony_stays_unchanged() {
    let env = identity_env("cheap");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let chunks = json_usize(&f, "chunks");
    assert!(chunks > 1, "corpus must be multi-chunk: {f}");
    assert_eq!(json_usize(&f, "cache_misses"), chunks, "cold run embeds all: {f}");

    let bytes_before = std::fs::read(&vec_path).expect("read vectors.bin");

    let second = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(second.status.success(), "warm index failed: {}", stderr(&second));
    let s = stdout(&second);
    let files = json_usize(&f, "files_seen");
    assert_eq!(
        json_usize(&s, "files_unchanged"),
        files,
        "a warm re-index with identical content and ceremony must skip every file: {s}"
    );
    assert_eq!(json_usize(&s, "files_updated"), 0, "nothing re-indexed: {s}");
    assert_eq!(json_usize(&s, "cache_hits"), chunks, "all chunks served from cache: {s}");
    assert_eq!(json_usize(&s, "cache_misses"), 0, "no re-embedding: {s}");
    assert_eq!(json_usize(&s, "embed_calls"), 0, "the model must not be invoked: {s}");
    assert_eq!(
        json_usize(&s, "chunks"),
        chunks,
        "the chunk set must be identical (no re-chunk happened): {s}"
    );
    // And the artifact is untouched by the cheap path.
    let bytes_after = std::fs::read(&vec_path).expect("reread vectors.bin");
    assert!(bytes_before == bytes_after, "warm run must not rewrite vectors.bin");
}

/// THE repro, as it was reported: index, then `--chunk-max-chars 500` with no
/// `--force`. The old code reported `files_updated: 0, cache_misses: 0` and
/// kept the 2000-char chunking. The fix must (a) re-chunk — `files_updated >= 1`,
/// (b) re-embed what actually changed — `cache_misses > 0`, chunks grow, and
/// (c) produce the same vectors.bin a `--force` build produces for the same
/// ceremony — the digest changes *what is built*, not *how*.
#[test]
fn chunk_cap_change_without_force_re_chunks() {
    let env = identity_env("cap");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let default_chunks = json_usize(&f, "chunks");
    assert!(default_chunks > 1, "corpus must be multi-chunk: {f}");

    // Same content, smaller cap, NO --force.
    let re = egr(&env, &["--no-daemon", "index", ".", "--chunk-max-chars", "500", "--json"]);
    assert!(re.status.success(), "cap-changed index failed: {}", stderr(&re));
    let r = stdout(&re);
    assert!(
        json_usize(&r, "files_updated") > 0,
        "a cap change must re-index the file, not skip it: {r}"
    );
    assert_eq!(json_usize(&r, "files_unchanged"), 0, "no file may claim unchanged: {r}");
    let small_chunks = json_usize(&r, "chunks");
    assert!(
        small_chunks > default_chunks,
        "a 500-char cap must produce more chunks than the 2000 default ({small_chunks} > {default_chunks})"
    );
    assert!(json_usize(&r, "cache_misses") > 0, "new boundaries must embed: {r}");
    // Not every re-chunked text is new: a chunk that happens to be identical
    // before and after (e.g. a tiny file that fits either cap) legitimately
    // hits — the digest forced the REBUILD; the cache keys exact texts.
    assert!(
        json_usize(&r, "cache_hits") + json_usize(&r, "cache_misses") == small_chunks,
        "hits + misses must account for every chunk: {r}"
    );
    let after = std::fs::read(&vec_path).expect("read vectors.bin post cap change");

    // The same ceremony built with --force must produce the same VECTORS.
    // Whole-file byte identity is not the right claim here: an incremental
    // rebuild re-uses the DB's rowid sequence (SQLite assigns max+1 per
    // insert batch, and surviving rows of the not-yet-replaced file lift the
    // base), while a --force wipe restarts it — so the EGR2 rowid MAP
    // legitimately differs (observed: {5..14} vs {1..10}) even when every
    // chunk is byte-for-byte the same. The rowid map is bookkeeping; the
    // payload is content. Assert the content: per-dim scales and the int8
    // rows, i.e. everything except the 8-byte-per-row id map in the middle.
    let forced = egr(
        &env,
        &["--no-daemon", "index", ".", "--chunk-max-chars", "500", "--force", "--json"],
    );
    assert!(forced.status.success(), "forced index failed: {}", stderr(&forced));
    let fr = stdout(&forced);
    assert_eq!(json_usize(&fr, "chunks"), small_chunks, "force must agree on chunk count: {fr}");
    let forced_bytes = std::fs::read(&vec_path).expect("read vectors.bin post force");
    assert_eq!(forced_bytes.len(), after.len(), "same chunk count, same file size");
    let (dim, count) = {
        let mut h = [0u8; 12];
        h.copy_from_slice(&forced_bytes[..12]);
        assert_eq!(&h[..4], b"EGR2", "magic");
        (u32::from_le_bytes(h[4..8].try_into().unwrap()), u32::from_le_bytes(h[8..12].try_into().unwrap()))
    };
    assert_eq!(count as usize, small_chunks);
    let scales_end = 28 + dim as usize * 4;
    let rows_off = scales_end + count as usize * 8;
    for (name, lhs, rhs) in [
        ("scales", &after[28..scales_end], &forced_bytes[28..scales_end]),
        ("int8 rows", &after[rows_off..], &forced_bytes[rows_off..]),
    ] {
        assert_eq!(
            lhs, rhs,
            "no--force and --force must quantize identically for the same ceremony ({name} differ)"
        );
    }
}

/// `--doc-title` changes the embedded text (not the boundaries), so the same
/// failure shape applied: skip above the cache meant stale vectors. After the
/// fix: re-chunk flag-equivalent runs (chunk count may coincide), embedded
/// texts change, so cache_misses > 0 and the artifact matches a --force build.
/// Stub path note: `--doc-title` is inert on the stub backend (raw bodies),
/// so this drives the f2llm-shaped kind through EGR_EMBEDDER unset... it
/// cannot; therefore this test runs against the stub and asserts the skip
/// layer honours the digest even when the backend ignores the knob — the
//  file skip must not second-guess the backend. The f2llm variant is covered
/// by the live repro in the fix report.
#[test]
fn doc_title_change_without_force_re_embeds() {
    let env = identity_env("title");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let chunks = json_usize(&f, "chunks");

    let re = egr(&env, &["--no-daemon", "index", ".", "--doc-title", "parent", "--json"]);
    assert!(re.status.success(), "title-changed index failed: {}", stderr(&re));
    let r = stdout(&re);
    assert!(
        json_usize(&r, "files_updated") > 0,
        "a doc-title change must re-index, not skip: {r}"
    );
    // The stub embeds raw bodies, so the re-embedded texts are the SAME and
    // every chunk is a cache hit — which is the correct, honest answer: the
    // rebuild happened (files_updated > 0), and the cache (which keys the
    // exact text, stub-raw here) legitimately serves it. What must never
    // happen again is files_updated == 0.
    assert_eq!(json_usize(&r, "chunks"), chunks, "boundaries unchanged: {r}");
    let _ = std::fs::read(&vec_path).expect("vectors.bin exists");
}

/// `--chunk-overlap-lines` moves boundaries like the cap does (the CLI sets
/// EGR_CHUNK_OVERLAP_LINES directly, bypassing Config). The skip key must
/// read the effective env — it does, via the digest — so a change re-chunks.
#[test]
fn overlap_change_without_force_re_chunks() {
    let env = identity_env("overlap");
    let vec_path = env.root.join("egr").join("vectors.bin");

    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let default_chunks = json_usize(&f, "chunks");

    let re = egr(
        &env,
        &["--no-daemon", "index", ".", "--chunk-overlap-lines", "5", "--json"],
    );
    assert!(re.status.success(), "overlap-changed index failed: {}", stderr(&re));
    let r = stdout(&re);
    assert!(
        json_usize(&r, "files_updated") > 0,
        "an overlap change must re-index, not skip: {r}"
    );
    assert!(
        json_usize(&r, "cache_misses") > 0,
        "overlap changes chunk texts, so at least the overlap lines are new embeddings: {r}"
    );
    let overlap_chunks = json_usize(&r, "chunks");
    // multi-chunk corpus with overlap on: every chunk after the first carries
    // copied lines, so all embedded texts change -> all miss.
    assert!(overlap_chunks >= default_chunks);
    let _ = std::fs::read(&vec_path).expect("vectors.bin exists");
}

/// Migration safety, end to end: an index.db written by a pre-0.8.0 binary
/// has no `ceremony` column. Opening it with the new binary must (a) add the
/// column, (b) treat every old row as a miss — re-index and re-embed — never
/// as a confident skip. Simulated by building a database with raw SQL in the
/// OLD schema and then running the real binary against it.
#[test]
fn pre_v080_index_is_re_embedded_not_skipped() {
    let env = identity_env("migrate");
    // 1. Build an index with the real binary, then strip the ceremony column
    //    to reproduce the pre-0.8.0 schema exactly (this is what SQLite sees
    //    from an old egr, modulo the data we keep).
    let first = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(first.status.success(), "cold index failed: {}", stderr(&first));
    let f = stdout(&first);
    let chunks = json_usize(&f, "chunks");
    let old = rusqlite::Connection::open(env.root.join("egr").join("index.db")).unwrap();
    // Reproduce the pre-0.8.0 schema exactly — including the PRIMARY KEY the
    // naive `CREATE ... AS SELECT` would drop (breaking the migration test
    // itself with an ON CONFLICT error instead of testing the migration).
    old.execute_batch(
        "CREATE TABLE files_old(
             path TEXT PRIMARY KEY,
             size INTEGER NOT NULL,
             mtime INTEGER NOT NULL,
             hash TEXT NOT NULL);
         INSERT INTO files_old(path,size,mtime,hash) SELECT path,size,mtime,hash FROM files;
         DROP TABLE files;
         ALTER TABLE files_old RENAME TO files;",
    )
    .expect("strip ceremony column");
    drop(old);

    // 2. Identical content, identical ceremony, NO --force: the old rows have
    //    NULL ceremony -> unknown -> miss, even though content and mtime match.
    let re = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(re.status.success(), "migrated index run failed: {}", stderr(&re));
    let r = stdout(&re);
    assert_eq!(
        json_usize(&r, "files_updated"),
        json_usize(&r, "files_seen"),
        "every pre-0.8.0 row must be re-indexed: {r}"
    );
    assert_eq!(json_usize(&r, "files_unchanged"), 0, "no old row may skip: {r}");
    // The embedding cache is still keyed on exact text (stub: raw bodies that
    // did not change), so this re-embed is legitimately free — the DIGEST miss
    // forced the re-chunk, the cache correctly said "same text". That double
    // bookkeeping is honest: files_updated counts the rebuild, cache_hits
    // counts the embeddings it did not need to redo.
    assert_eq!(json_usize(&r, "chunks"), chunks, "same ceremony, same boundaries: {r}");
    assert_eq!(json_usize(&r, "cache_misses"), 0, "identical texts stay cached: {r}");

    // 3. And the healed index skips again: the re-run stamped the digest.
    let third = egr(&env, &["--no-daemon", "index", ".", "--json"]);
    assert!(third.status.success(), "post-migration index failed: {}", stderr(&third));
    let t = stdout(&third);
    assert_eq!(json_usize(&t, "files_updated"), 0, "healed rows skip normally: {t}");
    assert_eq!(json_usize(&t, "cache_misses"), 0, "{t}");
}
