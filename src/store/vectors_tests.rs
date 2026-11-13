//! Byte-identity test for the streaming drop rebuild (`rebuild_vectors_from_db`),
//! in its own module so `store/tests.rs` stays under the 35 KB file cap. It
//! moved in intact from `store/tests.rs` at birth; nothing is shared except
//! the store's public test surface.

use super::Store;
use super::chunks::ChunkRow;
use super::vectors::{VecBatch, rebuild_vectors_from_db, rebuild_vectors_streaming};
use crate::embedder::{Embedder, StubEmbedder};

/// The streaming drop rebuild must be byte-identical to the old buffered
/// path (`Vec<Vec<u8>>` of surviving rows). RSS cannot be measured portably
/// in a unit test, so the structural guarantee replaces the measurement:
/// `rebuild_vectors_from_db` has no code path that can hold more than one
/// row of vector bytes (single reused `dim`-byte buffer + BufWriter). What
/// CAN regress silently is the byte layout — so this test reimplements the
/// old buffered shape here, from the same inputs, and compares every byte.
/// The reference is intentionally the old memory-hungry shape, scaled down.
#[test]
fn drop_rebuild_is_byte_identical_to_buffered_reference() {
    let dir = std::env::temp_dir().join(format!("egr-test-dropref-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut emb = StubEmbedder::new(8);
    let mut st = Store::open(&dir, emb.model_id(), 8).unwrap();
    // Three files, 20 chunks each; drop the middle one.
    for (name, tag) in [("a.txt", 'a'), ("b.txt", 'b'), ("c.txt", 'c')] {
        let rows: Vec<ChunkRow> = (0..20)
            .map(|i| ChunkRow {
                path: name.into(),
                start_line: i,
                end_line: i,
                hash: format!("{tag}{i}"),
                body: format!("body {tag}{i}"),
            })
            .collect();
        st.replace_file(name, 10, 1, &format!("hash-{tag}"), "digest-test", &rows)
            .unwrap();
    }
    rebuild_vectors_streaming(&st, &mut emb, VecBatch::MAX).unwrap();
    // Snapshot the pre-drop file so both paths see identical inputs.
    let snap = dir.join("pre-snapshot.bin");
    std::fs::write(&snap, std::fs::read(&st.vec_path).unwrap()).unwrap();

    st.delete_path("b.txt").unwrap();
    rebuild_vectors_from_db(&st).unwrap();
    let got = std::fs::read(&st.vec_path).unwrap();

    // Old buffered shape, against the same pre-drop bytes: header, then
    // scales, then rowids, then rows — the EGR2 layout in `store/mod`.
    let vi = crate::search::VectorIndex::open(&snap).unwrap();
    let mut stmt = st.db.prepare("SELECT id FROM chunks").unwrap();
    let surviving: std::collections::HashSet<i64> = stmt
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let mut n = 0u32;
    for row in 0..vi.count {
        if surviving.contains(&vi.rowid(row).unwrap()) {
            n += 1;
        }
    }
    let mut want = vec![0u8; crate::store::HEADER_FIXED];
    want[..4].copy_from_slice(crate::store::MAGIC);
    want[4..8].copy_from_slice(&vi.dim.to_le_bytes());
    want[8..12].copy_from_slice(&n.to_le_bytes());
    for s in &vi.scales() {
        want.extend_from_slice(&s.to_le_bytes());
    }
    for row in 0..vi.count {
        let rid = vi.rowid(row).unwrap();
        if surviving.contains(&rid) {
            want.extend_from_slice(&rid.to_le_bytes());
        }
    }
    for row in 0..vi.count {
        let rid = vi.rowid(row).unwrap();
        if surviving.contains(&rid) {
            want.extend_from_slice(vi.raw_row(row).unwrap());
        }
    }
    assert_eq!(got, want, "streaming drop rebuild must be byte-identical");
    assert!(super::validate(&st.vec_path).is_ok());
    assert_eq!(
        crate::search::VectorIndex::open(&st.vec_path)
            .unwrap()
            .count,
        40
    );
    let _ = std::fs::remove_dir_all(&dir);
}
