//! The pass-1 census must project with the cap pass 2 will ACTUALLY use.
//!
//! `retain_tree` chunks through `chunker::chunk()`, which reads
//! `chunker::chunk_max_chars()` — 500..=20000, `EGR_CHUNK_MAX_CHARS`-overridable.
//! Projecting with the `CHUNK_MAX_CHARS` constant instead under-reported the
//! chunk count by the ratio of the two caps (4× at a 500-char cap), so the
//! budget gate under-fired and `est_seconds` under-reported by the same factor.

use super::census;
use super::tests::tmp;

/// One line, repeated: the byte projection is what is under test, so the text
/// shape is deliberately trivial (the census never reads more than 8 KB).
fn tree(tag: &str, bytes: usize) -> std::path::PathBuf {
    let dir = tmp(tag);
    let line = "the chunker splits words on line boundaries under the cap\n";
    let mut body = String::new();
    while body.len() < bytes {
        body.push_str(line);
    }
    body.truncate(bytes - 1);
    body.push('\n');
    std::fs::write(dir.join("a.txt"), body).unwrap();
    dir
}

/// `est_chunks` is `bytes / effective_cap`, not `bytes / CHUNK_MAX_CHARS`.
/// A 4× cap reduction must move the projection 4× — the same factor by which
/// it moves the chunk count pass 2 produces.
#[test]
fn census_projects_with_the_effective_chunk_cap() {
    let _env = crate::testlock::env();
    let dir = tree("census-cap", 100_000);
    let bytes = 100_000f64;

    // SAFETY: `testlock::env()` is held for the whole test; no other test in
    // this process touches EGR_CHUNK_MAX_CHARS concurrently.
    unsafe { std::env::remove_var("EGR_CHUNK_MAX_CHARS") };
    let wide = census(&dir, true, f64::MAX, u64::MAX, false, 28).unwrap();
    let narrow_cap_projection = bytes / crate::chunker::CHUNK_MAX_CHARS as f64;
    assert!(
        (wide.est_chunks - narrow_cap_projection).abs() < 1.0,
        "default cap projects bytes/2000: got {} want ~{}",
        wide.est_chunks,
        narrow_cap_projection
    );

    // SAFETY: as above — the guard is held.
    unsafe { std::env::set_var("EGR_CHUNK_MAX_CHARS", "500") };
    let narrow = census(&dir, true, f64::MAX, u64::MAX, false, 28).unwrap();
    let narrow_projection = bytes / 500.0;
    assert!(
        (narrow.est_chunks - narrow_projection).abs() < 1.0,
        "a 500-char cap projects bytes/500: got {} want ~{}",
        narrow.est_chunks,
        narrow_projection
    );
    assert!(
        (narrow.est_chunks / wide.est_chunks - 4.0).abs() < 0.01,
        "the projection must move with the cap: {} vs {} (ratio {})",
        narrow.est_chunks,
        wide.est_chunks,
        narrow.est_chunks / wide.est_chunks
    );

    // SAFETY: as above — the guard is held.
    unsafe { std::env::remove_var("EGR_CHUNK_MAX_CHARS") };
}

/// The gate itself: a budget that the OLD projection passed must now refuse,
/// because the refusal is computed from the corrected projection. This is the
/// user-visible half of the defect (a run that overran `--budget` while
/// reporting it would fit).
#[test]
fn the_budget_gate_fires_at_the_effective_projection() {
    let _env = crate::testlock::env();
    let dir = tree("census-budget", 100_000);
    // SAFETY: `testlock::env()` is held for the whole test.
    unsafe { std::env::set_var("EGR_CHUNK_MAX_CHARS", "500") };
    // 200 chunks at 880 chunks/s ≈ 0.23 s projected. A 0.2 s budget is under
    // that and over the OLD 0.05 s projection (which used the 2000-char cap).
    let refused = census(&dir, true, 0.2, u64::MAX, false, 28);
    let Err(err) = refused else {
        panic!("a 0.2 s budget must refuse a tree that projects ~0.23 s, not pass it");
    };
    let msg = format!("{err}");
    assert!(
        msg.contains("budget exceeded"),
        "the refusal must name the budget: {msg}"
    );
    // SAFETY: as above — the guard is held.
    unsafe { std::env::remove_var("EGR_CHUNK_MAX_CHARS") };
}
