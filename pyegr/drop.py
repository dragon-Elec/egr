"""`drop`: unambiguous removal of a path or the whole index.

Ported from `src/commands/drop.rs`. Dropping never embeds: the EGR2 rowid map
makes the vector file derivable from the file itself, so the rebuild is a filter
over the existing rows, not a re-embed.

The two intent errors are command failures (exit 1), not usage: the argv is well
formed and the ambiguity is semantic.
"""

from __future__ import annotations

import dataclasses
import pathlib

from . import store as store_mod
from .store import Store, StoreError


class DropError(StoreError):
    """Drop could not be carried out; the message names what was missing."""


@dataclasses.dataclass(frozen=True, slots=True)
class DropResult:
    dropped: int
    #: The stored paths removed, in the order the index matched them. Empty for
    #: `--all`, where the oracle reports `scope` instead.
    paths: tuple[str, ...] = ()
    scope: str | None = None

    def as_json_obj(self) -> dict[str, object]:
        if self.scope is not None:
            return {"dropped": self.dropped, "scope": self.scope}
        # The oracle reports a COUNT here, not the list, despite the field name.
        return {"dropped": self.dropped, "paths": len(self.paths)}

    def human(self) -> str:
        if self.scope is not None:
            return f"dropped {self.dropped} chunks (all)"
        return f"dropped {self.dropped} chunks from {len(self.paths)} path(s)"


def _candidates(root: pathlib.Path, raw: str) -> list[str]:
    """Absolute strings to try, in the Rust order.

    A vanished path cannot be canonicalised, which is exactly why the raw and
    root-relative forms follow it: the index may still hold a path that no longer
    exists on disk.
    """
    out: list[str] = []
    try:
        out.append(str(pathlib.Path(raw).resolve(strict=True)))
    except OSError:
        pass
    joined = pathlib.Path(raw) if pathlib.Path(raw).is_absolute() else root / raw
    # Normalise without touching the filesystem: drop `.` and collapse `..` textually.
    out.append(str(pathlib.Path(*joined.parts)) if joined.parts else str(joined))
    out.append(raw)
    seen: set[str] = set()
    unique: list[str] = []
    for c in out:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique


def _rebuild_vectors(store: Store) -> None:
    """Keep the vectors whose chunk still exists; rewrite the file in place.

    Row bytes are read one at a time and re-quantised from their own stored int8
    values, so this is a byte copy, not arithmetic: the file's scales are reused.
    """
    meta = store_mod.read_meta(store.vec_path)
    rowids = store_mod.read_rowids(store.vec_path)
    keep = {int(r[0]) for r in store.db.execute("SELECT id FROM chunks")}
    survivors: list[tuple[int, list[float]]] = []
    scales = store_mod.read_scales(store.vec_path)
    for index, rid in enumerate(rowids):
        if rid not in keep:
            continue
        raw = store_mod.read_row(store.vec_path, meta, index)
        row = [float(b - 256 if b > 127 else b) / 127.0 * scales[i] for i, b in enumerate(raw)]
        survivors.append((rid, row))
    store_mod.write_vectors(
        store.vec_path,
        meta.dim,
        [row for _, row in survivors],
        [rid for rid, _ in survivors],
    )


def drop(root: pathlib.Path, *, path: str | None, all: bool) -> DropResult:
    if path is not None and all:
        raise DropError("drop takes either a path or --all, not both")
    if path is None and not all:
        raise DropError("specify a path or --all")

    st = Store.open_existing(root)
    if st is None:
        raise DropError(f"not indexed: {root}")

    model, dim_text = st.stored_backend()
    try:
        dim = int(dim_text)
    except ValueError as exc:
        raise DropError(f"corrupt index dim {dim_text!r}") from exc
    _ = model  # the EGR2 header carries no model; the DB's meta.model is the gate

    if all:
        dropped = st.drop_all()
        store_mod.write_vectors(st.vec_path, dim, [], [])
        return DropResult(dropped=dropped, scope="all")

    assert path is not None
    matches: tuple[str, ...] = ()
    for candidate in _candidates(root, path):
        found = st.match_indexed_paths(candidate)
        if found:
            matches = tuple(found)
            break
    if not matches:
        raise DropError(f"not indexed: {path}")

    dropped = 0
    for matched in matches:
        dropped += st.delete_path(matched)
    _rebuild_vectors(st)
    return DropResult(dropped=dropped, paths=matches)
