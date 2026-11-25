"""Read-only EGR2 `vectors.bin` reader.

Ported from `src/store/mod.rs` (layout constants) and `src/store/vectors.rs`
(layout math + validation) and `src/search.rs` (`VectorIndex::scan`).

Layout, all little-endian:

    [0..4)    magic b"EGR2"
    [4..8)    dim   u32
    [8..12)   count u32
    [12..28)  reserved (zero)
    [28..)    scales: dim * f32        per-dim max-abs calibration
    then      rowids: count * i64 LE   explicit row -> chunks.id map
    then      rows:   count * dim * u8 two's-complement int8, symmetric

Decode is `(byte as i8) / 127 * scale`, so a sign error inverts retrieval
silently (REVIEW.md B1). The rowid map lives inside the file so the DB and the
vectors cannot drift (B2): row -> chunk id is a lookup, never arithmetic.

Not implemented here, on purpose: the writer, the streaming rebuild and the
drop rebuild (the store lane owns those). This file never writes.
"""

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt

MAGIC = b"EGR2"
HEADER_FIXED = 28
MAX_DIM = 4096

_F32 = np.dtype(np.float32)
# Dequantize in blocks so the float32 working copy stays bounded: 4 MiB is
# ~16k rows at dim 64, ~1k at dim 1024. The Rust scan never materializes a
# float copy at all; this is the price of numpy and it is capped, not O(n).
_BLOCK_BYTES = 4 << 20


class VectorFileError(ValueError):
    """The artifact is missing, truncated, or claims an impossible shape."""


@dataclass(frozen=True, slots=True)
class VectorMeta:
    dim: int
    count: int


def scales_bytes(dim: int) -> int:
    return dim * 4


def rowids_bytes(count: int) -> int:
    return count * 8


def data_offset(dim: int, count: int) -> int:
    return HEADER_FIXED + scales_bytes(dim) + rowids_bytes(count)


def row_offset(dim: int, count: int, index: int) -> int:
    return data_offset(dim, count) + index * dim


def read_meta(path: Path) -> VectorMeta:
    """Header-only read. Cannot detect truncation past the header; `validate`
    is the check the scan path needs (N1)."""
    try:
        with path.open("rb") as f:
            header = f.read(HEADER_FIXED)
    except OSError as e:
        raise VectorFileError(f"cannot read vector file {path}: {e}") from e
    if len(header) < HEADER_FIXED:
        raise VectorFileError(
            f"vector file {path} is truncated: {len(header)} bytes of header"
        )
    if header[0:4] != MAGIC:
        raise VectorFileError(f"not an egr vector file (bad magic): {path}")
    dim, count = struct.unpack("<II", header[4:12])
    return VectorMeta(dim=dim, count=count)


def validate(path: Path) -> VectorMeta:
    """Magic, dim sanity and the EXACT file size the header claims.

    Any mismatch is an error with a rebuild instruction, never a panic in scan
    (N1). Mirrors `store::vectors::validate` message for message in spirit.
    """
    meta = read_meta(path)
    if meta.dim == 0 or meta.dim > MAX_DIM:
        raise VectorFileError(
            f"vector file dim {meta.dim} out of sane range — file corrupt; "
            "rerun `egr index`"
        )
    size = path.stat().st_size
    expect = data_offset(meta.dim, meta.count) + meta.count * meta.dim
    if size != expect:
        raise VectorFileError(
            f"vector file truncated/corrupt: {size} bytes, header claims "
            f"{expect} — killed write or full disk; rerun `egr index` to rebuild"
        )
    return meta


class VectorIndex:
    """mmap'd EGR2 file: header, scales, rowid map, int8 rows."""

    def __init__(self, path: Path) -> None:
        meta = validate(path)
        self.path = path
        self.dim = meta.dim
        self.count = meta.count
        try:
            self._file = path.open("rb")
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except OSError as e:
            raise VectorFileError(f"cannot mmap {path}: {e}") from e
        self._closed = False
        self._rowids_off = HEADER_FIXED + scales_bytes(self.dim)
        self._data_off = data_offset(self.dim, self.count)
        self._raw: npt.NDArray[np.int8] = np.frombuffer(
            self._mm,
            dtype=np.int8,
            count=self.count * self.dim,
            offset=self._data_off,
        ).reshape(self.count, self.dim)

    # -- artifact structure -------------------------------------------------

    def scales(self) -> npt.NDArray[np.float32]:
        return np.frombuffer(
            self._mm,
            dtype=_F32,
            count=self.dim,
            offset=HEADER_FIXED,
        ).copy()

    def rowids(self) -> npt.NDArray[np.int64]:
        # A copy, not a view: a view keeps the mmap exported and `close()`
        # then fails with BufferError for a caller that merely held the map.
        return np.frombuffer(
            self._mm,
            dtype=np.int64,
            count=self.count,
            offset=self._rowids_off,
        ).copy()

    def rowid(self, row: int) -> int:
        if not 0 <= row < self.count:
            raise VectorFileError(f"row {row} out of range (count {self.count})")
        return int(self.rowids()[row])

    def raw_row(self, row: int) -> npt.NDArray[np.int8]:
        """A copy: a view would keep the mmap exported and make `close()` raise
        BufferError for a caller that merely held a row."""
        if not 0 <= row < self.count:
            raise VectorFileError(f"row {row} out of range (count {self.count})")
        return self._raw[row].copy()

    def dequant_row(self, row: int) -> npt.NDArray[np.float32]:
        """Diagnostics and tests only — the scan dequantizes a block at a time."""
        return self.raw_row(row).astype(np.float32) / np.float32(127.0) * self.scales()

    # -- exact scan ---------------------------------------------------------

    def scan(self, query: npt.ArrayLike, top_k: int) -> list[tuple[int, float]]:
        """Exact brute-force ranking: score every row, keep `top_k`.

        Score is `dot / |row|`, i.e. cosine when `query` is unit-normalized
        (the search command normalizes it once, as `cmd_search` does). Rows
        with a zero norm are skipped. Ordering is score desc, row asc — the
        deterministic tie-break RRF relies on.
        """
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.size != self.dim:
            raise VectorFileError(
                f"query dim {q.size} != index dim {self.dim}"
            )
        n = self.count
        if n == 0 or top_k <= 0:
            return []
        factor = self.scales() / np.float32(127.0)
        scores = np.empty(n, dtype=np.float32)
        norms = np.empty(n, dtype=np.float32)
        per_block = max(1, _BLOCK_BYTES // (self.dim * 4))
        for start in range(0, n, per_block):
            stop = min(start + per_block, n)
            block = self._raw[start:stop].astype(np.float32)
            block *= factor
            scores[start:stop] = block @ q
            norms[start:stop] = np.einsum("ij,ij->i", block, block)
        live = np.flatnonzero(norms > 0.0)
        k = min(top_k, int(live.size))
        if k == 0:
            return []
        live_scores = scores[live] / np.sqrt(norms[live])
        if k < live.size:
            picked = live[np.argpartition(-live_scores, k - 1)[:k]]
            picked_scores = scores[picked] / np.sqrt(norms[picked])
        else:
            picked = live
            picked_scores = live_scores
        # Same final ordering as `scan_inner`: score desc, then row asc. Scores
        # must be permuted WITH their rows — taking `picked_scores[i]` after
        # sorting attaches the wrong score to a row.
        order = np.lexsort((picked, -picked_scores))[:k]
        rows = picked[order]
        row_scores = picked_scores[order]
        rowids = self.rowids()
        return [
            (int(rowids[row]), float(score))
            for row, score in zip(rows, row_scores)
        ]

    def close(self) -> None:
        if self._closed:
            return
        # Drop the ndarray before the mmap: an ndarray still holding an
        # exported buffer makes `mmap.close()` raise BufferError. Any view a
        # caller kept from `raw_row` also does, and that failure is honest.
        del self._raw
        self._closed = True
        self._mm.close()
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
