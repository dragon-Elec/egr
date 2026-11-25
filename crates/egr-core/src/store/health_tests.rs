// Prune/cache-health tests, split verbatim from tests.rs (35 KB cap;
// pure move, no logic changes).
// ------------------------------------------------------------------
// BUG 2: prune compares KIND, not bare existence. Split out of tests.rs
// (35 KB cap) as a pure move: no test logic, names or assertions
// changed. Shared fixtures (CountingEmb, rows_for, stub_cer,
// rebuild_vectors_cached, VecBatch) stay in tests.rs and are reused
// via `use super::tests::*`.
// ------------------------------------------------------------------

// Prune/cache-health tests, split verbatim from tests.rs (35 KB cap;
// pure move, no logic changes). Fixtures in tests.rs are `pub(crate)`
// so this sibling module can reuse them — the split-same-file idiom
// used by vectors_tests.
use super::Store;
use super::cache::rebuild_vectors_cached;
use super::tests::{CountingEmb, rows_for, stub_cer};
use super::vectors::VecBatch;

/// A stored path that is no longer a regular file must be pruned. The
/// reproduction: `rm g.txt && mkdir g.txt` leaves the path existing as a
/// DIRECTORY, and the walker never yields a directory as a file, so
/// `replace_file` cannot overwrite it — the old chunks were served forever
/// at rank 1.
#[test]
fn prune_handles_file_to_directory_swap() {
    let root = std::env::temp_dir().join("egr-test-prune-kind");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut st = Store::open(&root, "stub-8", 8).unwrap();

    // (a) a real file: kept.
    let keep = root.join("keep.txt");
    std::fs::write(&keep, "keep me\n").unwrap();
    let keep_s = keep.display().to_string();
    st.replace_file(
        &keep_s,
        8,
        1,
        "hk",
        &stub_cer(),
        &rows_for(&keep_s, &["keep me"]),
    )
    .unwrap();

    // (b) file -> directory: must prune.
    let swapped = root.join("g.txt");
    std::fs::write(&swapped, "old contents here\n").unwrap();
    let swapped_s = swapped.display().to_string();
    st.replace_file(
        &swapped_s,
        18,
        1,
        "ho",
        &stub_cer(),
        &rows_for(&swapped_s, &["old contents here"]),
    )
    .unwrap();
    std::fs::remove_file(&swapped).unwrap();
    std::fs::create_dir(&swapped).unwrap();
    std::fs::write(swapped.join("h.txt"), "inside dir\n").unwrap();

    // (c) directory -> file: the stored path is a CHILD of a directory that
    // is replaced by a file, so the child is gone and must be pruned. (The
    // same path switching kinds is a different case: it is a regular file
    // again and the walker will re-index it.)
    let gone = root.join("d2f");
    std::fs::create_dir(&gone).unwrap();
    std::fs::write(gone.join("inner.txt"), "dir contents\n").unwrap();
    let gone_s = gone.join("inner.txt").display().to_string();
    st.replace_file(
        &gone_s,
        13,
        1,
        "hg",
        &stub_cer(),
        &rows_for(&gone_s, &["dir contents"]),
    )
    .unwrap();
    std::fs::remove_dir_all(&gone).unwrap();
    std::fs::write(&gone, "now a file\n").unwrap();

    // (d) deleted outright: pruned.
    let deleted = root.join("deleted.txt");
    std::fs::write(&deleted, "bye\n").unwrap();
    let deleted_s = deleted.display().to_string();
    st.replace_file(
        &deleted_s,
        4,
        1,
        "hd",
        &stub_cer(),
        &rows_for(&deleted_s, &["bye"]),
    )
    .unwrap();
    std::fs::remove_file(&deleted).unwrap();

    let removed = st.prune_missing_under(&root.display().to_string()).unwrap();
    // The three non-file paths go; the real file stays.
    assert_eq!(removed, 3, "exactly the non-file paths must be pruned");
    let left: Vec<String> = {
        let mut q = st
            .db
            .prepare("SELECT DISTINCT path FROM chunks ORDER BY path")
            .unwrap();
        q.query_map([], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    };
    assert_eq!(left, vec![keep_s], "only the real file survives: {left:?}");
    // The `files` rows for pruned paths are gone too, so a re-created file
    // is a fresh insert rather than a stale "unchanged" skip.
    let files: i64 = st
        .db
        .query_row(
            "SELECT count(*) FROM files WHERE path=?1",
            [&swapped_s],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(files, 0, "prune must also drop the `files` row");
}

/// A symlink to a file is a legitimate indexed target and must NOT be
/// pruned; only a symlink that no longer resolves to a regular file is.
#[cfg(unix)]
#[test]
fn prune_keeps_symlinks_to_files() {
    let root = std::env::temp_dir().join("egr-test-prune-symlink");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut st = Store::open(&root, "stub-8", 8).unwrap();
    let real = root.join("real.txt");
    std::fs::write(&real, "real body\n").unwrap();
    let link = root.join("link.txt");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let link_s = link.display().to_string();
    st.replace_file(
        &link_s,
        10,
        1,
        "hl",
        &stub_cer(),
        &rows_for(&link_s, &["real body"]),
    )
    .unwrap();
    // Symlink to a DIRECTORY is not a file target and must prune.
    let dir_link = root.join("dirlink.txt");
    std::os::unix::fs::symlink(&root, &dir_link).unwrap();
    let dir_link_s = dir_link.display().to_string();
    st.replace_file(
        &dir_link_s,
        4,
        1,
        "hd",
        &stub_cer(),
        &rows_for(&dir_link_s, &["dir link"]),
    )
    .unwrap();

    let removed = st.prune_missing_under(&root.display().to_string()).unwrap();
    assert_eq!(removed, 1, "only the directory symlink is pruned");
    let left: Vec<String> = {
        let mut q = st.db.prepare("SELECT DISTINCT path FROM chunks").unwrap();
        q.query_map([], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    };
    assert_eq!(
        left,
        vec![link_s],
        "symlink to a file must survive: {left:?}"
    );
}

#[test]
fn stale_cache_rows_are_pruned() {
    let dir = std::env::temp_dir().join("egr-test-cache-prune");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut st = Store::open(&dir, "stub-8", 8).unwrap();
    st.replace_file(
        "a.txt",
        1,
        1,
        "fa",
        &stub_cer(),
        &rows_for("a.txt", &["old body"]),
    )
    .unwrap();
    {
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, 1);
        assert_eq!(s.pruned, 0);
    }
    let n: i64 = st
        .db
        .query_row("SELECT count(*) FROM chunk_vectors", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 1, "cache holds one row after the cold run");
    // Replace the content entirely: the old key disappears from this
    // run's key set and its row must be pruned in the same run.
    st.replace_file(
        "a.txt",
        2,
        2,
        "fb",
        &stub_cer(),
        &rows_for("a.txt", &["brand new body"]),
    )
    .unwrap();
    let mut emb = CountingEmb::raw(8);
    let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
    assert_eq!(s.misses, 1);
    assert_eq!(s.pruned, 1, "the old body's cache row must be pruned");
    let n: i64 = st
        .db
        .query_row("SELECT count(*) FROM chunk_vectors", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 1, "only the current run's key survives");
}

#[test]
fn cache_respects_batch_bound() {
    // SPEC §2/§3: embed_batch must never see more than VecBatch::MAX
    // texts — on the cold pass (all misses), the warm pass (no calls)
    // and a mixed hit/miss corpus.
    let dir = std::env::temp_dir().join("egr-test-cache-batch");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut st = Store::open(&dir, "stub-8", 8).unwrap();
    let bodies: Vec<String> = (0..VecBatch::MAX * 3)
        .map(|i| format!("body {i}"))
        .collect();
    let refs: Vec<&str> = bodies.iter().map(String::as_str).collect();
    st.replace_file(
        "big.txt",
        1,
        1,
        "fb",
        &stub_cer(),
        &rows_for("big.txt", &refs),
    )
    .unwrap();
    {
        let mut emb = CountingEmb::raw(8);
        let s = rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(s.misses, VecBatch::MAX * 3);
        assert!(
            emb.max_batch <= VecBatch::MAX,
            "embed_batch received {} texts, bound is {}",
            emb.max_batch,
            VecBatch::MAX
        );
    }
    // warm: zero embeds
    {
        let mut emb = CountingEmb::raw(8);
        rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
        assert_eq!(emb.texts_seen, 0, "warm run must embed nothing");
    }
    // mixed: add new content so hits and misses share pages
    let extra: Vec<String> = (0..VecBatch::MAX + VecBatch::MAX / 2)
        .map(|i| format!("extra body {i}"))
        .collect();
    let refs2: Vec<&str> = extra.iter().map(String::as_str).collect();
    st.replace_file(
        "more.txt",
        1,
        1,
        "fm",
        &stub_cer(),
        &rows_for("more.txt", &refs2),
    )
    .unwrap();
    let mut emb = CountingEmb::raw(8);
    rebuild_vectors_cached(&st, &mut emb, VecBatch::MAX, None).unwrap();
    assert!(
        emb.max_batch <= VecBatch::MAX,
        "embed_batch received {} texts on a mixed hit/miss corpus, bound is {}",
        emb.max_batch,
        VecBatch::MAX
    );
}
