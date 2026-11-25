"""Declarative fixture for `search` parity: a hand-built index, no indexer.

The fixture is deliberately NOT produced by `egr index`. It is a valid EGR2 +
SQLite artifact assembled here from a fixed chunk list, so the golden can be
committed and the test suite runs with no Rust binary, no corpus walk and no
model. The oracle is still the binary: `tools/make_search_fixture.py` builds
this exact index, runs `egr search` against it, and records the JSON in
`expected.json`.

Paths stored in the index are relative (`alpha.rs`, `docs/beta.md`) so the
artifact is portable. Search prints them verbatim; nothing canonicalizes on a
read. Chunk bodies live only in the DB (`chunks_fts`), so the corpus files are
not needed either.
"""

import sqlite3
from pathlib import Path

import numpy as np

from pyegr.stub_embedder import STUB_DIM, embed_text

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "search"
FIXTURE_INDEX = FIXTURE_DIR / "index"
FIXTURE_EXPECTED = FIXTURE_DIR / "expected.json"

MAGIC = b"EGR2"
HEADER_FIXED = 28

# (path, start_line, end_line, body). `alpha.rs` carries three chunks on
# purpose: it is the per-file cap fixture. `getUserById` and `maxUnavailable`
# are the camelCase prefix cases; the punctuated bodies exercise fts_tokens.
CHUNKS: list[tuple[str, int, int, str]] = [
    (
        "alpha.rs",
        1,
        4,
        "fn open_session(user: &str) -> Session { let token = sign(key); }",
    ),
    (
        "alpha.rs",
        5,
        8,
        "pub fn getUserById(id: u64) -> Option<User> { users.get(&id) }",
    ),
    (
        "alpha.rs",
        9,
        12,
        "the rollout waits for maxUnavailable pods before continuing",
    ),
    (
        "docs/beta.md",
        1,
        6,
        "Registry example: registry.example.com serves the signing key.",
    ),
    (
        "docs/beta.md",
        7,
        12,
        "On-call rotation and incident severity are documented here.",
    ),
    (
        "gamma.py",
        1,
        5,
        "def rotate_signing_key(store): store.replace(old, new_token)",
    ),
    (
        "gamma.py",
        6,
        10,
        "cache invalidation happens after the session token expires",
    ),
    ("delta.txt", 1, 3, "shopping list: eggs, milk, chocolate"),
    (
        "eps.log",
        1,
        2,
        "[ 12.3] kernel: USB disconnect, device descriptor read/64 error -71",
    ),
]

# Each case is the option set the oracle was run with. `detail` is always
# `paths` unless stated; the fixture never needs a body to prove ranking.
CASES: list[dict[str, object]] = [
    {"query": "signing key rotation", "k": 10},
    {"query": "getUserById", "k": 10},
    {"query": "maxUnavailable", "k": 10},
    {"query": "token", "k": 10},
    {"query": "the", "k": 10, "per_file": 1},
    {"query": "signing key", "k": 10, "per_file": 0},
    {"query": "signing key", "k": 3},
    {"query": "signing key", "k": 10, "vector_weight": 0.0},
    {"query": "signing key", "k": 10, "lexical_weight": 0.0},
    {"query": "on-call registry.example.com", "k": 10},
    {"query": "USB disconnect", "k": 5, "detail": "full"},
    # `snippet`: the `match` object (located line + verbatim quote). Term and
    # preview locators both appear, so the ladder is pinned, not one state.
    {"query": "signing key rotation", "k": 10, "detail": "snippet"},
    {"query": "USB disconnect", "k": 5, "detail": "snippet"},
    {"query": "the", "k": 10, "per_file": 1, "detail": "snippet"},
]

_SCHEMA = """
PRAGMA journal_mode=DELETE;
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE chunks(
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    mtime INTEGER NOT NULL,
    size INTEGER NOT NULL,
    hash TEXT NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(body, tokenize='porter unicode61');
CREATE INDEX idx_chunks_path ON chunks(path);
CREATE TABLE files(
    path TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime INTEGER NOT NULL,
    hash TEXT NOT NULL, ceremony TEXT);
CREATE TABLE chunk_vectors(
    key TEXT PRIMARY KEY, model_id TEXT NOT NULL, dim INTEGER NOT NULL,
    vec BLOB NOT NULL);
"""


def _round_half_away(x: np.ndarray) -> np.ndarray:
    """`f32::round`: halves away from zero, not numpy's banker's rounding."""
    return np.sign(x) * np.floor(np.abs(x) + np.float32(0.5))


def vector_bytes(rows: np.ndarray) -> bytes:
    """Quantize fp32 rows exactly as `store::write_vectors` does (EGR2)."""
    dim = rows.shape[1]
    if rows.shape[0] == 0:
        scales = np.ones(dim, dtype=np.float32)
    else:
        scales = np.max(np.abs(rows), axis=0).astype(np.float32)
    scales[scales == 0.0] = np.float32(1.0)
    q = np.clip(rows / scales, np.float32(-1.0), np.float32(1.0)) * np.float32(127.0)
    q = _round_half_away(q).astype(np.int8)
    out = bytearray()
    out += MAGIC
    out += int(dim).to_bytes(4, "little")
    out += int(rows.shape[0]).to_bytes(4, "little")
    out += b"\x00" * (HEADER_FIXED - 12)
    out += scales.tobytes()
    out += np.arange(1, rows.shape[0] + 1, dtype=np.int64).tobytes()
    out += q.astype(np.uint8).tobytes()
    return bytes(out)


def build_index(index_dir: Path) -> None:
    """Write a complete `<dir>/index.db` + `vectors.bin` for `CHUNKS`."""
    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / "index.db"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_SCHEMA)
        conn.execute(
            "INSERT INTO meta(key,value) VALUES ('model',?),('dim',?)",
            (f"stub-{STUB_DIM}", str(STUB_DIM)),
        )
        for i, (path, start, end, body) in enumerate(CHUNKS, start=1):
            conn.execute(
                "INSERT INTO chunks(id,path,start_line,end_line,mtime,size,hash) "
                "VALUES (?,?,?,?,?,?,?)",
                (i, path, start, end, 1_700_000_000, len(body), f"h{i}"),
            )
            conn.execute(
                "INSERT INTO chunks_fts(rowid, body) VALUES (?, ?)", (i, body)
            )
        conn.commit()
    finally:
        conn.close()
    rows = np.stack([embed_text(body) for _, _, _, body in CHUNKS])
    (index_dir / "vectors.bin").write_bytes(vector_bytes(rows))
