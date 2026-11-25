"""SQLite + FTS5 chunk store and the EGR2 vectors artifact.

Parity source: ``src/store/{mod,chunks,vectors}.rs`` at a821c33. The schema DDL
below is copied verbatim (indentation included) so a Python-written
``index.db`` dumps identically to a Rust-written one and either side can open
the other's index.

Meta rows actually written by the Rust side, and their meaning:

``model``
    Full model identity string (``stub-256``, ``f2llm-80m-q8:<w>:<t>``). A
    different value on open is the model swap gate, a hard error.
``dim``
    Embedding width, decimal text. Gated together with ``model``.
``query_task``
    Query-side ceremony recorded by ``index`` (``egr-query-task`` style env
    value, default ``"code retrieval"``). Optional; absence means "unknown",
    which ``search`` treats as not-a-mismatch.

The document ceremony digest is **not** a meta row: it lives in
``files.ceremony``, one value per indexed file, and it is the last field of the
skip key that ``file_unchanged`` compares. Older indexes carry NULL there and
NULL must read as "unknown" (a miss), never "matches".

``mtime`` is whole Unix seconds (``Duration::as_secs`` on the Rust side), stored
on every chunk row of a file. ``hash`` is the full blake3 hex of file content
(``files.hash``) or of one chunk's body (``chunks.hash``).

The FTS body is a separate table (``chunks_fts`` is a normal FTS5 table, not
external-content), so deleting a chunk means deleting both rows; ``resolve``
reads metadata from ``chunks`` and ``chunk_body`` reads text from
``chunks_fts``.
"""

import os
import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass
import stat
from pathlib import Path
from typing import Any

import blake3  # ty: ignore[import-not-found]  # user-site install; ty does not read ~/.local

MAGIC = b"EGR2"
HEADER_FIXED = 28
MAX_SANE_DIM = 4096
"""Mirror of ``vectors::validate``: dim 0 or > 4096 is a corrupt file."""

_READ_BLOCK = 1 << 20


class StoreError(Exception):
    """Base class for every store failure; the message is user-facing."""


class Fts5Unavailable(StoreError):
    """This interpreter's sqlite3 was built without FTS5."""


class ModelMismatch(StoreError):
    """The index was built by a different model or embedding width."""


class CorruptIndex(StoreError):
    """The database is missing rows it promised, or is structurally invalid."""


class VectorFileError(StoreError):
    """``vectors.bin`` is absent, truncated, or not an EGR2 file."""


@dataclass(frozen=True, slots=True)
class ResolvedChunk:
    """One chunk id resolved to what a citation needs (``resolve``)."""

    id: int
    path: str
    start_line: int
    end_line: int
    mtime: int
    size: int


@dataclass(frozen=True, slots=True)
class ChunkRow:
    """One chunk to insert: text plus its line range and body hash."""

    path: str
    start_line: int
    end_line: int
    hash: str
    body: str


@dataclass(frozen=True, slots=True)
class StoreMeta:
    """The EGR2 header fields (``read_meta``)."""

    dim: int
    count: int


# Copied byte-for-byte from ``Store::init`` in src/store/mod.rs (statements
# only; the two PRAGMAs are executed separately because a PRAGMA inside
# executescript is silent about its result row). Keeping the text identical is
# what makes ``sqlite_master.sql`` — and therefore ``.schema`` — match.
_SCHEMA_DDL = """\
CREATE TABLE IF NOT EXISTS meta(
                 key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
                 id INTEGER PRIMARY KEY,
                 path TEXT NOT NULL,
                 start_line INTEGER NOT NULL,
                 end_line INTEGER NOT NULL,
                 mtime INTEGER NOT NULL,
                 size INTEGER NOT NULL,
                 hash TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 body, tokenize='porter unicode61');
CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
CREATE TABLE IF NOT EXISTS files(
                 path TEXT PRIMARY KEY,
                 size INTEGER NOT NULL,
                 mtime INTEGER NOT NULL,
                 hash TEXT NOT NULL,
                 ceremony TEXT);
CREATE TABLE IF NOT EXISTS chunk_vectors(
                 key TEXT PRIMARY KEY,
                 model_id TEXT NOT NULL,
                 dim INTEGER NOT NULL,
                 vec BLOB NOT NULL);"""


# ---------------------------------------------------------------------------
# Hashing and stat helpers (Rust: blake3 over the bytes handed to the embedder)
# ---------------------------------------------------------------------------


def hash_bytes(data: bytes) -> str:
    """Full blake3 hex, the format of ``chunks.hash`` and ``files.hash``."""
    return blake3.blake3(data).hexdigest()


def hash_text(text: str) -> str:
    """blake3 of the UTF-8 bytes, i.e. what Rust hashes for ``&str``."""
    return hash_bytes(text.encode())


def hash_file(path: Path) -> str:
    """blake3 of a file, streamed. Equal to ``hash_text(read_text(path))``
    for UTF-8 files, which is the only kind ``index`` stores."""
    hasher = blake3.blake3()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_READ_BLOCK), b""):
            hasher.update(block)
    return hasher.hexdigest()


def file_mtime(path: Path) -> int:
    """Whole Unix seconds, as Rust stamps it (``as_secs``)."""
    return int(path.stat().st_mtime)


def escape_like(value: str) -> str:
    """Escape LIKE wildcards for ``ESCAPE '~'`` (Rust ``escape_like``)."""
    return value.replace("~", "~~").replace("%", "~%").replace("_", "~_")


def _is_indexed_file(path: str) -> bool:
    """True when the stored path still names a regular file.

    Follows symlinks (a symlink to a file is a legitimate target). Only ENOENT
    and ENOTDIR prove absence; any other stat failure keeps the row so a
    transient permission error cannot silently prune a servable index
    (src/store/chunks.rs:30).
    """
    try:
        return stat.S_ISREG(Path(path).stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


# ---------------------------------------------------------------------------
# Schema and connection
# ---------------------------------------------------------------------------


def require_fts5(db: sqlite3.Connection) -> None:
    """Fail loudly if this sqlite3 lacks FTS5 or the porter tokenizer.

    The BM25 leg and every ``chunks_fts`` write depend on it, so a store that
    cannot create the virtual table must refuse rather than half-work.
    """
    probe = "temp.egr_fts5_probe"
    try:
        db.execute(f"CREATE VIRTUAL TABLE {probe} USING fts5(body)")
        db.execute(f"DROP TABLE {probe}")
        db.execute(
            f"CREATE VIRTUAL TABLE {probe} USING fts5(body, tokenize='porter unicode61')"
        )
        db.execute(f"DROP TABLE {probe}")
    except sqlite3.OperationalError as exc:
        raise Fts5Unavailable(
            "this Python's sqlite3 has no usable FTS5 module "
            f"(sqlite {sqlite3.sqlite_version}): the BM25 leg cannot work. "
            "Install a CPython built against SQLite with FTS5 enabled."
        ) from exc


def _get_meta(db: sqlite3.Connection, key: str) -> str | None:
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return None if row is None else str(row[0])


def _connect(db_path: Path) -> sqlite3.Connection:
    # isolation_level=None: autocommit, transactions opened explicitly, which
    # is the rusqlite default and keeps replace_file's BEGIN/COMMIT explicit.
    return sqlite3.connect(db_path, isolation_level=None)


class Store:
    """Open index database plus the path of its sibling ``vectors.bin``."""

    __slots__ = ("db", "vec_path")

    def __init__(self, db: sqlite3.Connection, vec_path: Path) -> None:
        self.db = db
        self.vec_path = vec_path

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def open(cls, root: Path | str, model_id: str, dim: int) -> "Store":
        """Create ``<root>/egr/`` if needed and initialise/gate the schema.

        A WRITE path (constraint 7): callers are index-type commands. The
        model/dim gate refuses to mix vectors from two models.
        """
        directory = Path(root) / "egr"
        directory.mkdir(parents=True, exist_ok=True)
        vec_path = directory / "vectors.bin"
        db = _connect(directory / "index.db")
        try:
            _init(db, model_id, dim)
        except BaseException:
            db.close()
            raise
        return cls(db, vec_path)

    @classmethod
    def open_existing(cls, root: Path | str) -> "Store | None":
        """Open an index without a backend; ``None`` when never indexed.

        Read path: nothing is created. ``sqlite3.connect`` would create the
        file, so the existence check must come first (constraint 7).
        """
        directory = Path(root) / "egr"
        db_path = directory / "index.db"
        if not db_path.is_file():
            return None
        return cls(_connect(db_path), directory / "vectors.bin")

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- meta --------------------------------------------------------------

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO meta(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def get_meta(self, key: str) -> str | None:
        return _get_meta(self.db, key)

    def stored_backend(self) -> tuple[str, str]:
        """Stored ``(model, dim)``; a missing key is a corrupt index."""
        out: list[str] = []
        for key in ("model", "dim"):
            value = _get_meta(self.db, key)
            if value is None:
                raise CorruptIndex(f"index meta missing '{key}' (corrupt index?)")
            out.append(value)
        return out[0], out[1]

    def cached_vectors(self, model_id: str, dim: int) -> int:
        """Rows a rebuild could serve from ``chunk_vectors`` without inference."""
        row = self.db.execute(
            "SELECT count(*) FROM chunk_vectors WHERE model_id=? AND dim=?",
            (model_id, dim),
        ).fetchone()
        assert row is not None
        return int(row[0])

    # -- files -------------------------------------------------------------

    def file_unchanged(
        self,
        path: str,
        size: int,
        mtime: int,
        hash_hex: str,
        ceremony: str | None,
    ) -> bool:
        """Incremental skip: every field of the file row matches.

        ``ceremony IS ?`` not ``= ?`` on purpose: an old row has NULL there and
        NULL must read as "unknown" (a miss), so a pre-0.8.0 index re-embeds
        once instead of skipping over inputs it cannot name.
        """
        row = self.db.execute(
            "SELECT count(*) FROM files "
            "WHERE path=? AND size=? AND mtime=? AND hash=? AND ceremony IS ?",
            (path, size, mtime, hash_hex, ceremony),
        ).fetchone()
        assert row is not None
        return int(row[0]) > 0

    def replace_file(
        self,
        path: str,
        size: int,
        mtime: int,
        file_hash: str,
        ceremony: str,
        rows: Sequence[ChunkRow],
    ) -> tuple[int, int]:
        """Atomic per-file replace in one transaction.

        Returns ``(removed, inserted)``. Chunk ids are assigned monotonically by
        SQLite, so the EGR2 rowid map written from a later rebuild matches these
        ids; a caller that re-inserts the same files in the same order gets the
        same ids a Rust index would have produced for them.
        """
        db = self.db
        db.execute("BEGIN")
        try:
            dead = [int(r[0]) for r in db.execute("SELECT id FROM chunks WHERE path=?", (path,))]
            removed = db.execute("DELETE FROM chunks WHERE path=?", (path,)).rowcount
            db.executemany("DELETE FROM chunks_fts WHERE rowid=?", ((cid,) for cid in dead))
            for row in rows:
                cursor = db.execute(
                    "INSERT INTO chunks(path,start_line,end_line,mtime,size,hash) "
                    "VALUES (?,?,?,?,?,?)",
                    (row.path, row.start_line, row.end_line, mtime, size, row.hash),
                )
                chunk_id = cursor.lastrowid
                if chunk_id is None:
                    raise CorruptIndex("chunk insert returned no rowid")
                db.execute(
                    "INSERT INTO chunks_fts(rowid, body) VALUES (?,?)",
                    (chunk_id, row.body),
                )
            db.execute(
                "INSERT INTO files(path,size,mtime,hash,ceremony) VALUES (?,?,?,?,?) "
                "ON CONFLICT(path) DO UPDATE SET size=excluded.size, "
                "mtime=excluded.mtime, hash=excluded.hash, ceremony=excluded.ceremony",
                (path, size, mtime, file_hash, ceremony),
            )
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        return removed, len(rows)

    def delete_path(self, path: str) -> int:
        """Remove every chunk + FTS row + the files row for one path."""
        db = self.db
        db.execute("BEGIN")
        try:
            dead = [int(r[0]) for r in db.execute("SELECT id FROM chunks WHERE path=?", (path,))]
            removed = db.execute("DELETE FROM chunks WHERE path=?", (path,)).rowcount
            db.executemany("DELETE FROM chunks_fts WHERE rowid=?", ((cid,) for cid in dead))
            db.execute("DELETE FROM files WHERE path=?", (path,))
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        return removed

    def prune_missing_under(self, directory: str) -> int:
        """Delete indexed files under ``directory`` that no longer exist.

        Scope is separator-aware (``dir`` prunes under ``dir`` but never
        ``dirz``), same as Rust `escape_like` + ``/`` suffix.
        """
        paths = [
            str(r[0])
            for r in self.db.execute(
                "SELECT DISTINCT path FROM chunks WHERE path = ? OR path LIKE ? ESCAPE '~'",
                (directory, f"{escape_like(directory)}/%"),
            )
        ]
        removed = 0
        for path in paths:
            if not _is_indexed_file(path):
                removed += self.delete_path(path)
        return removed

    def drop_all(self) -> int:
        """Empty the index in one transaction; returns the old chunk count."""
        count = self.count()
        db = self.db
        db.execute("BEGIN")
        try:
            db.execute("DELETE FROM chunks")
            db.execute("DELETE FROM chunks_fts")
            db.execute("DELETE FROM files")
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        # Best-effort, mirroring Rust: a locked checkpoint is not a failed drop.
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.OperationalError:
            pass
        return count

    def count(self) -> int:
        row = self.db.execute("SELECT count(*) FROM chunks").fetchone()
        assert row is not None
        return int(row[0])

    # -- reads -------------------------------------------------------------

    def chunk_page(self, offset: int, limit: int) -> list[tuple[int, str]]:
        """``(id, body)`` page in id order; bounded memory (SPEC §2.2)."""
        return [
            (int(r[0]), str(r[1]))
            for r in self.db.execute(
                "SELECT c.id, f.body FROM chunks_fts f "
                "JOIN chunks c ON c.id = f.rowid ORDER BY c.id LIMIT ? OFFSET ?",
                (limit, offset),
            )
        ]

    def chunk_page_with_path(self, offset: int, limit: int) -> list[tuple[int, str, str]]:
        """``(id, path, body)`` page; ceremony needs the file name."""
        return [
            (int(r[0]), str(r[1]), str(r[2]))
            for r in self.db.execute(
                "SELECT c.id, c.path, f.body FROM chunks_fts f "
                "JOIN chunks c ON c.id = f.rowid ORDER BY c.id LIMIT ? OFFSET ?",
                (limit, offset),
            )
        ]

    def ids_under_scope(self, scope: str) -> list[int]:
        """Chunk ids for a file path or a directory prefix (S2, escaped)."""
        return [
            int(r[0])
            for r in self.db.execute(
                "SELECT id FROM chunks WHERE path = ? OR path LIKE ? ESCAPE '~'",
                (scope, f"{escape_like(scope)}/%"),
            )
        ]

    def match_indexed_paths(self, prefix: str) -> list[str]:
        """Distinct stored paths equal to ``prefix`` or under ``prefix/``."""
        return [
            str(r[0])
            for r in self.db.execute(
                "SELECT DISTINCT path FROM chunks WHERE path = ? OR path LIKE ? ESCAPE '~'",
                (prefix, f"{escape_like(prefix)}/%"),
            )
        ]

    def resolve(self, ids: Sequence[int]) -> list[ResolvedChunk]:
        """Chunk metadata for citations; a vanished id is a hard error (M2)."""
        out: list[ResolvedChunk] = []
        for chunk_id in ids:
            row = self.db.execute(
                "SELECT id, path, start_line, end_line, mtime, size FROM chunks WHERE id=?",
                (chunk_id,),
            ).fetchone()
            if row is None:
                raise CorruptIndex(
                    f"chunk {chunk_id} vanished from DB — index inconsistent; "
                    "rerun `egr index`"
                )
            out.append(
                ResolvedChunk(
                    id=int(row[0]),
                    path=str(row[1]),
                    start_line=int(row[2]),
                    end_line=int(row[3]),
                    mtime=int(row[4]),
                    size=int(row[5]),
                )
            )
        return out

    def chunk_body(self, chunk_id: int) -> str:
        row = self.db.execute(
            "SELECT body FROM chunks_fts WHERE rowid=?", (chunk_id,)
        ).fetchone()
        if row is None:
            raise CorruptIndex(
                f"chunk {chunk_id} body missing — index inconsistent; rerun `egr index`"
            )
        return str(row[0])

    def vec_meta(self) -> StoreMeta:
        return read_meta(self.vec_path)


def _init(db: sqlite3.Connection, model_id: str, dim: int) -> None:
    require_fts5(db)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript(_SCHEMA_DDL)
    # Ceremony-digest migration (Rust detects it by probing the column). Fresh
    # tables already have it from the DDL above; an older index does not.
    columns = {str(row[1]) for row in db.execute("PRAGMA table_info(files)")}
    if "ceremony" not in columns:
        db.execute("ALTER TABLE files ADD COLUMN ceremony TEXT")
    model = _get_meta(db, "model")
    stored_dim = _get_meta(db, "dim")
    if model is None or stored_dim is None:
        db.execute(
            "INSERT INTO meta(key,value) VALUES ('model',?),('dim',?)",
            (model_id, str(dim)),
        )
    elif model != model_id or stored_dim != str(dim):
        raise ModelMismatch(
            f"index built with model '{model}' dim {stored_dim}; refusing to mix "
            f"with '{model_id}' dim {dim}. Run `egr index --force` against the "
            "same root to rebuild."
        )


# ---------------------------------------------------------------------------
# EGR2 vectors.bin: layout math, header/validation, rowid map, writer
# ---------------------------------------------------------------------------


def scales_bytes(dim: int) -> int:
    return dim * 4


def rowids_bytes(count: int) -> int:
    return count * 8


def data_offset(dim: int, count: int) -> int:
    """Offset of row 0: header + per-dim f32 scales + i64 rowid map."""
    return HEADER_FIXED + scales_bytes(dim) + rowids_bytes(count)


def row_offset(dim: int, count: int, index: int) -> int:
    return data_offset(dim, count) + index * dim


def read_meta(path: Path | str) -> StoreMeta:
    """Header-only read; ``validate`` adds the exact-size check (N1)."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(HEADER_FIXED)
    except OSError as exc:
        raise VectorFileError(f"vectors.bin unreadable: {path}: {exc}") from exc
    if len(header) < HEADER_FIXED:
        raise VectorFileError(f"not an egr vector file (short header): {path}")
    if header[:4] != MAGIC:
        raise VectorFileError(f"not an egr vector file (bad magic): {path}")
    dim, count = struct.unpack("<II", header[4:12])
    return StoreMeta(dim=dim, count=count)


def validate(path: Path | str) -> StoreMeta:
    """Magic, dim sanity and exact file size; any mismatch names a rebuild."""
    meta = read_meta(path)
    if meta.dim == 0 or meta.dim > MAX_SANE_DIM:
        raise VectorFileError(
            f"vector file dim {meta.dim} out of sane range — file corrupt; "
            "rerun `egr index`"
        )
    size = os.stat(path).st_size
    expect = data_offset(meta.dim, meta.count) + meta.count * meta.dim
    if size != expect:
        raise VectorFileError(
            f"vector file truncated/corrupt: {size} bytes, header claims {expect} — "
            "killed write or full disk; rerun `egr index` to rebuild"
        )
    return meta


def read_rowids(path: Path | str) -> list[int]:
    """The explicit row -> ``chunks.rowid`` map from inside the file.

    Reads only the map region (8 B/chunk), never the vectors, so a caller can
    join DB ids to vector rows without touching the row data.
    """
    meta = read_meta(path)
    with open(path, "rb") as handle:
        handle.seek(HEADER_FIXED + scales_bytes(meta.dim))
        raw = handle.read(rowids_bytes(meta.count))
    if len(raw) != rowids_bytes(meta.count):
        raise VectorFileError("vector file truncated in the rowid map; rerun `egr index`")
    if meta.count == 0:
        return []
    return list(struct.unpack(f"<{meta.count}q", raw))


def rowid_index(path: Path | str) -> dict[int, int]:
    """``{chunk_id: vector row index}``."""
    return {chunk_id: index for index, chunk_id in enumerate(read_rowids(path))}


def read_scales(path: Path | str) -> tuple[float, ...]:
    meta = read_meta(path)
    with open(path, "rb") as handle:
        handle.seek(HEADER_FIXED)
        raw = handle.read(scales_bytes(meta.dim))
    if len(raw) != scales_bytes(meta.dim):
        raise VectorFileError("vector file truncated in the scales; rerun `egr index`")
    return struct.unpack(f"<{meta.dim}f", raw)


def read_row(path: Path | str, meta: StoreMeta, index: int) -> bytes:
    """Raw int8 row bytes (decode: ``byte as i8 / 127 * scales[i]``)."""
    if not 0 <= index < meta.count:
        raise VectorFileError(f"vector row {index} out of range 0..{meta.count}")
    with open(path, "rb") as handle:
        handle.seek(row_offset(meta.dim, meta.count, index))
        row = handle.read(meta.dim)
    if len(row) != meta.dim:
        raise VectorFileError("vector file truncated in the row data; rerun `egr index`")
    return row


def _numpy() -> Any:
    # Imported lazily: numpy costs ~50-100 ms of interpreter start-up, and the
    # read path (search/status) must not pay it (migration doc, "Start-up").
    try:
        import numpy
    except ImportError as exc:
        raise VectorFileError(
            "writing vectors.bin needs numpy (only the write path imports it)"
        ) from exc
    return numpy


def write_vectors(
    path: Path | str,
    dim: int,
    rows: Sequence[Sequence[float]],
    rowids: Sequence[int],
    model_id: str = "",
) -> None:
    """Atomic ``vectors.bin`` write: scales + rowid map + int8 rows.

    ``model_id`` is accepted for signature parity with Rust and not stored: the
    EGR2 header has no model field (the DB's ``meta.model`` is the gate).

    Quantization mirrors ``write_vectors``/``finish_vectors_file`` in
    src/store/vectors.rs, including float32 rounding and half-away-from-zero
    rounding. numpy is used because float32 semantics cannot be reproduced from
    Python floats without per-operation struct round-trips.
    """
    np = _numpy()
    if dim <= 0 or dim > MAX_SANE_DIM:
        raise VectorFileError(f"refusing to write dim {dim}")
    if len(rows) != len(rowids):
        raise VectorFileError("rows/rowids length mismatch")
    try:
        matrix = np.asarray(rows, dtype=np.float32)
    except ValueError as exc:
        raise VectorFileError(f"vector rows are ragged: {exc}") from exc
    if not rows:
        matrix = np.zeros((0, dim), dtype=np.float32)
    expected_shape = (len(rowids), dim)
    if matrix.shape != expected_shape:
        raise VectorFileError(
            f"vector matrix shape {matrix.shape}, expected {expected_shape}"
        )
    count = len(rowids)
    if count:
        scales = np.max(np.abs(matrix), axis=0).astype(np.float32)
    else:
        scales = np.zeros(dim, dtype=np.float32)
    scales = np.where(scales == 0, np.float32(1.0), scales).astype(np.float32)
    quotient = np.clip(matrix / scales, np.float32(-1.0), np.float32(1.0)).astype(np.float32)
    scaled = (quotient * np.float32(127.0)).astype(np.float32)
    # Rust f32::round is half away from zero; np.round is banker's.
    rounded = np.where(
        scaled >= 0,
        np.floor(scaled + np.float32(0.5)),
        np.ceil(scaled - np.float32(0.5)),
    )
    quantized = rounded.astype(np.int8)

    blob = bytearray()
    blob += MAGIC
    blob += struct.pack("<II", dim, count)
    blob += b"\x00" * (HEADER_FIXED - 12)
    blob += scales.astype("<f4").tobytes()
    if count:
        blob += struct.pack(f"<{count}q", *rowids)
    blob += quantized.tobytes()

    target = Path(path)
    tmp = target.with_suffix(".tmp")
    with open(tmp, "wb") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)
