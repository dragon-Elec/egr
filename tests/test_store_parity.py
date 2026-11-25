"""Parity tests for :mod:`pyegr.store` against the Rust store layer.

The fixture ``tests/fixtures/rust_index`` is a real ``index.db`` +
``vectors.bin`` written by ``egr 0.9.1`` over ``tests/fixtures/tree`` (3 chunks,
2 files, stub-256), with ``golden.json`` recording every row, body and the
vector header. Those tests run without a binary.

Tests marked ``requires_bin`` run the oracle itself when ``$EGR_BIN`` is set:
Rust-written indexes over ``probe/corpus`` and a copy of ``src/`` are read by
Python, and a Python-written index is served by the Rust binary.
"""

import json
import os
import shutil
import sqlite3
import struct
import subprocess
from pathlib import Path

import pytest

from pyegr import store as st

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
RUST_INDEX = FIXTURES / "rust_index"
GOLDEN = json.loads((RUST_INDEX / "golden.json").read_text())
EGR_BIN = os.environ.get("EGR_BIN")

requires_bin = pytest.mark.skipif(
    not EGR_BIN or not Path(EGR_BIN).is_file(),
    reason="set EGR_BIN to the egr binary to run oracle parity tests",
)


def _run_egr(*args: str, cwd: Path) -> dict:
    """Run ``egr --json`` and parse stdout; stderr is kept for the failure."""
    env = dict(os.environ, EGR_NO_DAEMON="1", EGR_QUIET="1")
    env.pop("EGR_EMBEDDER", None)
    proc = subprocess.run(
        [str(EGR_BIN), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, f"egr {' '.join(args)} failed: {proc.stderr}"
    return json.loads(proc.stdout)


def _rust_index(root: Path, target: Path, *, expect_chunks: int | None = None) -> dict:
    payload = _run_egr("index", str(target), "--embedder", "stub", "--json", cwd=root)
    if expect_chunks is not None:
        assert payload["chunks"] == expect_chunks, payload
    return payload


def _copy_fixture_root(tmp_path: Path) -> Path:
    """A root whose ``egr/`` holds the committed Rust-written index."""
    root = tmp_path / "root"
    (root / "egr").mkdir(parents=True)
    shutil.copy(RUST_INDEX / "index.db", root / "egr" / "index.db")
    shutil.copy(RUST_INDEX / "vectors.bin", root / "egr" / "vectors.bin")
    return root


# ---------------------------------------------------------------------------
# Golden fixture: a real Rust-written index read by Python, no binary needed
# ---------------------------------------------------------------------------


def test_rust_written_db_reads_identically(tmp_path: Path) -> None:
    root = _copy_fixture_root(tmp_path)
    opened = st.Store.open_existing(root)
    assert opened is not None
    with opened as store:
        assert store.stored_backend() == ("stub-256", "256")
        assert store.count() == 3
        assert store.get_meta("query_task") == "code retrieval"

        ids = [chunk["id"] for chunk in GOLDEN["chunks"]]
        resolved = store.resolve(ids)
        assert [r.id for r in resolved] == ids
        for got, want in zip(resolved, GOLDEN["chunks"], strict=True):
            assert got.path == want["path"]
            assert got.start_line == want["start_line"]
            assert got.end_line == want["end_line"]
            assert got.mtime == want["mtime"]
            assert got.size == want["size"]

        # Chunk text comes from the FTS content table; both the single-body and
        # paged readers must return the bytes Rust wrote.
        for want in GOLDEN["chunks"]:
            assert store.chunk_body(want["id"]) == want["body"]
        page = store.chunk_page(0, 10)
        assert [cid for cid, _ in page] == ids
        assert [body for _, body in page] == [c["body"] for c in GOLDEN["chunks"]]
        with_path = store.chunk_page_with_path(0, 10)
        assert [(cid, p, b) for cid, p, b in with_path] == [
            (c["id"], c["path"], c["body"]) for c in GOLDEN["chunks"]
        ]

        # The skip key is readable back exactly as Rust stamped it.
        for want in GOLDEN["files"]:
            assert store.file_unchanged(
                want["path"], want["size"], want["mtime"], want["hash"], want["ceremony"]
            )
        alpha = next(f for f in GOLDEN["files"] if f["path"].endswith("alpha.txt"))
        assert not store.file_unchanged(
            alpha["path"], alpha["size"], alpha["mtime"], alpha["hash"], "different-digest"
        )


def test_python_schema_dump_matches_rust(tmp_path: Path) -> None:
    store = st.Store.open(tmp_path / "fresh", "stub-256", 256)
    try:
        rows = [
            list(r)
            for r in store.db.execute(
                "SELECT type, name, sql FROM sqlite_master ORDER BY rowid"
            )
        ]
    finally:
        store.close()
    assert rows == GOLDEN["schema"]
    # meta: `model` and `dim` are the open gate; `query_task` is written by the
    # index command, not by Store.open.
    fresh = sqlite3.connect(tmp_path / "fresh" / "egr" / "index.db")
    assert dict(fresh.execute("SELECT key, value FROM meta").fetchall()) == {
        "model": GOLDEN["meta"]["model"],
        "dim": GOLDEN["meta"]["dim"],
    }


def test_file_hashes_match_rust(tmp_path: Path) -> None:
    """blake3 hex is identical to what Rust stored for the same file bytes."""
    for want in GOLDEN["files"]:
        suffix = want["path"].split("fixtures/tree/", 1)[1]
        local = FIXTURES / "tree" / suffix
        assert st.hash_text(local.read_text()) == want["hash"]
        assert st.hash_file(local) == want["hash"]


def test_vectors_header_and_rowid_map_match_golden() -> None:
    vec = RUST_INDEX / "vectors.bin"
    meta = st.validate(vec)
    assert meta == st.StoreMeta(dim=GOLDEN["vectors"]["dim"], count=GOLDEN["vectors"]["count"])
    assert st.read_meta(vec) == meta
    assert st.read_rowids(vec) == GOLDEN["vectors"]["rowids"]
    assert st.rowid_index(vec) == {rid: i for i, rid in enumerate(GOLDEN["vectors"]["rowids"])}
    scales = st.read_scales(vec)
    assert len(scales) == meta.dim
    assert all(scale > 0 for scale in scales)
    for index in range(meta.count):
        row = st.read_row(vec, meta, index)
        assert len(row) == meta.dim
    assert st.data_offset(meta.dim, meta.count) + meta.count * meta.dim == vec.stat().st_size


# ---------------------------------------------------------------------------
# Write side: replace_file, skip key, scopes, drop
# ---------------------------------------------------------------------------


def _rows(path: str, bodies: list[str]) -> list[st.ChunkRow]:
    return [
        st.ChunkRow(path=path, start_line=i + 1, end_line=i + 1, hash=st.hash_text(body), body=body)
        for i, body in enumerate(bodies)
    ]


def test_replace_file_is_atomic_and_fts_follows(tmp_path: Path) -> None:
    store = st.Store.open(tmp_path / "root", "stub-256", 4)
    try:
        rows = _rows("/x/a.txt", ["first body about lanterns", "second body about fog"])
        assert store.replace_file("/x/a.txt", 100, 1700000000, st.hash_text("whole"), "dg", rows) == (0, 2)
        assert store.count() == 2
        assert [body for _, body in store.chunk_page(0, 10)] == [r.body for r in rows]
        assert store.file_unchanged("/x/a.txt", 100, 1700000000, st.hash_text("whole"), "dg")

        # Same path again: the old rows and their FTS shadows are deleted in the
        # same transaction, ids restart above the old ones.
        one = _rows("/x/a.txt", ["replacement body about lenses"])
        assert store.replace_file("/x/a.txt", 50, 1700000001, st.hash_text("new"), "dg2", one) == (2, 1)
        assert store.count() == 1
        page = store.chunk_page(0, 10)
        # SQLite reuses rowid 1 once the table is empty (no AUTOINCREMENT).
        assert [(cid, body) for cid, body in page] == [(1, one[0].body)]
        hits = store.db.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?", ('"lantern"*',)
        ).fetchall()
        assert hits == []
        assert not store.file_unchanged("/x/a.txt", 100, 1700000000, st.hash_text("whole"), "dg")

        # Empty chunk set: rows go, the file fact stays (Rust replace_file).
        assert store.replace_file("/x/a.txt", 0, 1700000002, st.hash_text("empty"), "dg", []) == (1, 0)
        assert store.count() == 0
        assert store.file_unchanged("/x/a.txt", 0, 1700000002, st.hash_text("empty"), "dg")
    finally:
        store.close()


def test_ceremony_null_is_unknown_not_a_match(tmp_path: Path) -> None:
    store = st.Store.open(tmp_path / "root", "stub-256", 4)
    try:
        store.db.execute(
            "INSERT INTO files(path,size,mtime,hash,ceremony) VALUES ('/old',1,2,'h',NULL)"
        )
        assert not store.file_unchanged("/old", 1, 2, "h", "digest")
        assert store.file_unchanged("/old", 1, 2, "h", None)
    finally:
        store.close()


def test_model_gate_refuses_a_swap(tmp_path: Path) -> None:
    root = tmp_path / "root"
    st.Store.open(root, "stub-256", 256).close()
    st.Store.open(root, "stub-256", 256).close()
    with pytest.raises(st.ModelMismatch):
        st.Store.open(root, "stub-384", 384)
    with pytest.raises(st.ModelMismatch):
        st.Store.open(root, "stub-256", 384)


def test_stored_backend_requires_meta(tmp_path: Path) -> None:
    store = st.Store.open(tmp_path / "root", "stub-256", 4)
    try:
        store.db.execute("DELETE FROM meta WHERE key='model'")
        with pytest.raises(st.CorruptIndex):
            store.stored_backend()
    finally:
        store.close()


def test_scope_matching_is_separator_aware(tmp_path: Path) -> None:
    store = st.Store.open(tmp_path / "root", "stub-256", 4)
    try:
        for path in ("/t/dir/a", "/t/dirz/b", "/t/dir/c", "/t/we_ird"):
            store.replace_file(path, 1, 1, "h", "dg", _rows(path, [path]))
        assert sorted(store.ids_under_scope("/t/dir")) == [1, 3]
        assert store.match_indexed_paths("/t/dir") == ["/t/dir/a", "/t/dir/c"]
        assert store.ids_under_scope("/t/we_ird") == [4]
        assert st.escape_like("/t/we_ird") == "/t/we~_ird"
    finally:
        store.close()


def test_prune_missing_and_drop_all(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    (root / "keep").mkdir(parents=True)
    (root / "keep" / "a.txt").write_text("alpha")
    (root / "gone.txt").write_text("temporary")
    store = st.Store.open(tmp_path / "index", "stub-256", 4)
    try:
        for path in (str(root / "keep" / "a.txt"), str(root / "gone.txt")):
            store.replace_file(path, 1, 1, "h", "dg", _rows(path, ["body"]))
        (root / "gone.txt").unlink()
        assert store.prune_missing_under(str(root)) == 1
        assert store.count() == 1
        assert store.drop_all() == 1
        assert store.count() == 0
        assert store.db.execute("SELECT count(*) FROM files").fetchone() == (0,)
        assert store.db.execute("SELECT count(*) FROM chunks_fts").fetchone() == (0,)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# vectors.bin writer (layout only; byte-identity vs Rust needs an embedder)
# ---------------------------------------------------------------------------


def test_write_vectors_layout_and_quantization(tmp_path: Path) -> None:
    path = tmp_path / "egr" / "vectors.bin"
    path.parent.mkdir()
    st.write_vectors(path, 3, [[0.5, -1.0, 0.0], [0.25, 0.0, 2.0]], [7, 9], "stub-256")
    assert st.validate(path) == st.StoreMeta(dim=3, count=2)
    assert path.stat().st_size == st.data_offset(3, 2) + 2 * 3
    assert st.read_rowids(path) == [7, 9]
    assert st.read_scales(path) == (0.5, 1.0, 2.0)  # zero dim normalised to 1.0
    assert st.read_row(path, st.StoreMeta(3, 2), 0) == bytes([127, 129, 0])
    assert st.read_row(path, st.StoreMeta(3, 2), 1) == bytes([64, 0, 127])
    assert not (tmp_path / "egr" / "vectors.tmp").exists()
    raw = path.read_bytes()
    assert raw[:4] == b"EGR2"
    assert struct.unpack("<II", raw[4:12]) == (3, 2)
    assert raw[12:28] == b"\x00" * 16


def test_write_vectors_empty_and_rejects_bad_shapes(tmp_path: Path) -> None:
    path = tmp_path / "vectors.bin"
    st.write_vectors(path, 4, [], [])
    assert st.validate(path) == st.StoreMeta(dim=4, count=0)
    assert st.read_rowids(path) == []
    with pytest.raises(st.VectorFileError):
        st.write_vectors(path, 4, [[1.0]], [])
    with pytest.raises(st.VectorFileError):
        st.write_vectors(path, 4, [[1.0, 2.0]], [1])


def test_bad_vector_files_are_named(tmp_path: Path) -> None:
    bad_magic = tmp_path / "bad.bin"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 40)
    with pytest.raises(st.VectorFileError, match="bad magic"):
        st.read_meta(bad_magic)
    short = tmp_path / "short.bin"
    short.write_bytes(b"EGR2")
    with pytest.raises(st.VectorFileError, match="short header"):
        st.read_meta(short)
    truncated = tmp_path / "trunc.bin"
    st.write_vectors(truncated, 4, [[1.0, 1.0, 1.0, 1.0]], [1])
    truncated.write_bytes(truncated.read_bytes()[:-1])
    with pytest.raises(st.VectorFileError, match="truncated"):
        st.validate(truncated)


def test_mtime_is_whole_seconds(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("x")
    value = st.file_mtime(path)
    assert isinstance(value, int)
    assert value == int(path.stat().st_mtime)


# ---------------------------------------------------------------------------
# Live oracle: Python reads Rust-written indexes, Rust reads Python-written DBs
# ---------------------------------------------------------------------------


@requires_bin
@pytest.mark.parametrize(
    ("source", "expected_chunks"),
    # 50 is the probe corpus contract; the src count follows the checked-out
    # tree (790 on main, 774 on this branch), so Rust's own report is the gate.
    [("probe/corpus", 50), ("src", None)],
)
def test_live_rust_written_index_reads_in_python(
    tmp_path: Path, source: str, expected_chunks: int | None
) -> None:
    tree = tmp_path / "tree"
    shutil.copytree(ROOT / source, tree, ignore=shutil.ignore_patterns("egr"))
    payload = _rust_index(tmp_path, tree, expect_chunks=expected_chunks)
    expected_chunks = payload["chunks"]

    opened = st.Store.open_existing(tree)
    assert opened is not None
    with opened as store:
        assert store.count() == expected_chunks
        page = store.chunk_page_with_path(0, expected_chunks + 1)
        assert len(page) == expected_chunks
        assert [cid for cid, _, _ in page] == sorted(cid for cid, _, _ in page)
        # Every body must come back byte-identical to the source file's lines.
        for cid, path, body in page:
            resolved = store.resolve([cid])[0]
            assert resolved.path == path
            source_text = Path(path).read_text()
            assert body in source_text, path
            assert 1 <= resolved.start_line <= resolved.end_line
        assert store.vec_meta().count == expected_chunks
        assert all(st.read_scales(store.vec_path))


@requires_bin
def test_live_rust_serves_a_python_written_db(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    shutil.copytree(FIXTURES / "tree", tree)
    _rust_index(tmp_path, tree, expect_chunks=3)
    rust_results = _run_egr(
        "search", "--root", str(tree), "--embedder", "stub", "--json", "lantern", cwd=tmp_path
    )
    rust_status = _run_egr("status", "--root", str(tree), "--json", cwd=tmp_path)

    # Snapshot exactly what Rust stored, then remove its index.
    rust_db = sqlite3.connect(tree / "egr" / "index.db")
    chunk_rows = rust_db.execute(
        "SELECT c.id, c.path, c.start_line, c.end_line, c.mtime, c.size, c.hash, f.body "
        "FROM chunks c JOIN chunks_fts f ON f.rowid=c.id ORDER BY c.id"
    ).fetchall()
    file_rows = {
        r[0]: r
        for r in rust_db.execute("SELECT path, size, mtime, hash, ceremony FROM files")
    }
    rust_db.close()
    rust_schema = GOLDEN["schema"]
    shutil.rmtree(tree / "egr")

    # Write the same index with Python, in Rust's chunk-id order.
    store = st.Store.open(tree, "stub-256", 256)
    try:
        by_path: dict[str, list[tuple]] = {}
        for row in chunk_rows:
            by_path.setdefault(row[1], []).append(row)
        for path, group in by_path.items():
            _, size, mtime, file_hash, ceremony = file_rows[path]
            rows = [st.ChunkRow(path, r[2], r[3], r[6], r[7]) for r in group]
            assert store.replace_file(path, size, mtime, file_hash, ceremony, rows) == (0, len(rows))
        assert store.count() == 3
        schema = [
            list(r)
            for r in store.db.execute("SELECT type, name, sql FROM sqlite_master ORDER BY rowid")
        ]
    finally:
        store.close()
    assert schema == rust_schema

    # The vectors file Rust wrote is reusable: Python's rows produced the same
    # ids, so the rowid map still points at the same chunks. This isolates the
    # DB under test; Python's own writer is covered by the layout tests.
    shutil.copy(RUST_INDEX / "vectors.bin", tree / "egr" / "vectors.bin")

    py_results = _run_egr(
        "search", "--root", str(tree), "--embedder", "stub", "--json", "lantern", cwd=tmp_path
    )
    py_status = _run_egr("status", "--root", str(tree), "--json", cwd=tmp_path)
    assert py_results["results"] == rust_results["results"]
    assert py_results["files"] == rust_results["files"]
    assert py_status["chunks"] == rust_status["chunks"] == 3
    assert py_status["model"] == "stub-256"
    assert py_status["vectors"] == "consistent"
