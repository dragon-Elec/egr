"""`index`: walk -> chunk -> store -> rebuild ``vectors.bin`` (the real run).

Port of ``src/commands/index.rs``, ``src/store/cache.rs::rebuild_vectors_cached``
and ``src/store/vectors.rs::finish_vectors_file``. The layers it joins are the
ones already ported (``walk``, ``chunker``, ``ceremony``, ``store``); this
module is the orchestration plus the telemetry the JSON contract requires.

Why each seam is where it is:

* The walk and the per-file filter are ``pyegr.walk``'s — the same pair
  ``index --dry-run`` uses — so a dry run cannot promise chunks the real run
  skips.
* The skip tuple is ``(size, mtime, blake3(text), ceremony digest)``.
  ``Store.file_unchanged`` compares all four, so a chunk-cap or ``--doc-title``
  change re-chunks on its own (§9.1) while texts that are literally identical
  still hit the embedding cache for free.
* The cache key is the blake3 of the EXACT string handed to the model, not of
  the chunk body: an f2llm rename changes the ``title:`` prefix and therefore
  the vector. ``model_id`` and ``dim`` gate every probe.
* Embedding goes through the daemon (``pyegr.daemon``). This front end has no
  in-process model, so a missing daemon is a named failure naming the remedy —
  never a silent local load (constraint 6).

``--force`` parks the old index by RENAME and restores it on any failure up to
the moment the new vectors are committed. The rule is the Rust one and it is
not a nicety: the wipe used to be the only stage guaranteed to complete.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import blake3
import numpy as np
import numpy.typing as npt

from . import ceremony, chunker, runtime_gate, store, walk
from .ceremony import Kind
from .errors import CommandError, encode_json
from .index_embed import Embedder, cache_salt, open_embedder, preflight
from .store import ChunkRow, Store, StoreError

#: ``store::vectors::VecBatch::MAX``: one ``embed_batch`` never sees more than
#: this many texts, so a long chunk cannot balloon peak attention memory.
VEC_BATCH = 64

#: ``store::vectors::VecBatch::MAX``: one ``embed_batch`` never sees more than
#: this many texts, so a long chunk cannot balloon peak attention memory.
VEC_BATCH = 64

# ---------------------------------------------------------------------------
# --force: park by rename, restore on failure
# ---------------------------------------------------------------------------


class _Parked:
    """The old index, renamed aside and not yet released (D1).

    ``commit()`` disarms the guard once ``vectors.bin`` has been replaced;
    ``__exit__`` puts the old bytes back on ANY failure — including
    ``KeyboardInterrupt``, which is the shape a Ctrl-C takes here.
    """

    __slots__ = ("_armed", "_err", "live", "park")

    def __init__(self, live: Path, park: Path, armed: bool, err: TextIO) -> None:
        self.live = live
        self.park = park
        self._armed = armed
        self._err = err

    def __enter__(self) -> _Parked:
        return self

    def __exit__(self, *exc: object) -> None:
        if not self._armed or not self.park.exists():
            return
        self._armed = False
        # A partial <root>/egr must not survive: a half index that reports a
        # chunk count is worse than the complete one the user had. If it cannot
        # be cleared, the old bytes stay under the park path and the message
        # says where — restoring over a live directory would destroy both.
        if self.live.exists():
            import shutil

            try:
                shutil.rmtree(self.live)
            except OSError as err:
                self._err.write(
                    f"index --force: could not clear the partial index {self.live} "
                    f"({err}); the previous index is intact at {self.park}\n"
                )
                return
        try:
            self.park.rename(self.live)
        except OSError as err:
            self._err.write(
                f"index --force: could not restore the previous index from "
                f"{self.park} ({err}); move it back to {self.live} by hand\n"
            )
            return
        self._err.write("index --force: rebuild failed — previous index restored\n")

    def commit(self) -> None:
        """Disarm and drop the parked bytes. Deliberately infallible: the new
        index is already complete, and failing the command now would report a
        broken run for a leftover directory (the next --force reclaims it)."""
        self._armed = False
        if not self.park.exists():
            return
        import shutil

        try:
            shutil.rmtree(self.park)
        except OSError as err:
            self._err.write(
                f"index --force: rebuilt successfully but could not remove the "
                f"parked previous index {self.park} ({err}); the next --force will "
                "reclaim it\n"
            )


def park(root: Path, *, quiet: bool, err: TextIO) -> _Parked:
    """Move ``<root>/egr`` aside. An unarmed guard when there is nothing there.

    An orphaned park (a forced run killed between rename and commit) is
    discarded, not restored: the live index is the newer one by definition.
    """
    import shutil

    live = root / "egr"
    park_dir = walk.force_park_path(root)
    if park_dir.exists():
        try:
            shutil.rmtree(park_dir)
        except OSError as exc:
            raise CommandError(
                f"clear orphaned force park {park_dir}: {exc}"
            ) from exc
        if not quiet:
            err.write(
                "index --force: discarded an orphaned park from an interrupted "
                f"run ({park_dir})\n"
            )
    if not live.exists():
        return _Parked(live, park_dir, armed=False, err=err)
    try:
        live.rename(park_dir)
    except OSError as exc:
        raise CommandError(
            f"park {live} -> {park_dir} before the forced rebuild: {exc}"
        ) from exc
    if not quiet:
        err.write(
            f"index --force: previous index parked at {park_dir} until the rebuild "
            "succeeds\n"
        )
    return _Parked(live, park_dir, armed=True, err=err)


# ---------------------------------------------------------------------------
# vectors.bin rebuild (cache-aware)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CacheStats:
    """Telemetry for ``_rebuild_vectors_cached``: ``hits + misses == chunks``."""

    hits: int = 0
    misses: int = 0
    embedded: int = 0
    pruned: int = 0
    embed_ms: int = 0
    embed_calls: int = 0
    vectors_ms: int = 0


def _finish_vectors(st: Store, dim: int, rowids: list[int], spill: Path) -> None:
    """Quantize the fp32 spill into EGR2 and rename it into place.

    The writer is ``store.write_vectors`` — the ONE implementation, so this
    path cannot drift from every other writer in the tree. It sees the spill as
    an mmap, so the corpus is never a Python list; its own scale pass does
    materialize one float32 copy of the matrix (``count * dim * 4``: 51 KB for
    the 50-chunk probe, ~6 MB for a 5k-chunk tree at dim 320), which is inside
    the §2.2 residency line for the tree sizes `index` is run on.
    """
    count = len(rowids)
    if count:
        # The spill is the fp32 copy of the corpus, on disk (§2.2): the rows
        # are views into that mmap, and the writer materializes one contiguous
        # float32 matrix from them. That copy is ``count * dim * 4`` — 51 KB
        # for the 50-chunk probe, ~6 MB for a 5k-chunk tree at dim 320 — and it
        # is the price of using the ONE writer instead of a second quantizer.
        matrix = np.memmap(spill, dtype="<f4", mode="r", shape=(count, dim))
        rows: Sequence[Sequence[float]] = list(matrix)
    else:
        rows = []
    store.write_vectors(st.vec_path, dim, rows, rowids)


def _rebuild_vectors_cached(
    st: Store,
    emb: Embedder,
    *,
    salt: str = "",
    batch: int = VEC_BATCH,
    progress: Callable[[int, int], None] | None = None,
) -> CacheStats:
    """Embed only chunks whose key has no valid cache row; write every row.

    Byte-identical to the uncached rebuild: the cache serves fp32 rows that
    were themselves written from the same embedder, and the EGR2 tail is the
    shared writer. Hits and misses are assembled in PAGE order before the
    spill, because row i in the file must be DB row i.
    """
    batch = max(1, min(batch, VEC_BATCH))
    dim = emb.dim
    model_id = emb.model_id
    stats = CacheStats()
    total = st.count()
    spill = st.vec_path.with_suffix(".spill")
    rowids: list[int] = []
    offset = 0
    db = st.db
    # `embed_ms` is time inside embed_batch ONLY; every other millisecond this
    # function spends is `vectors` (cache probes, spill, quantize, fsync, prune).
    # One stage split so "embedding" is never quoted as the whole rebuild.
    embed_ns = 0.0
    t_vectors = time.perf_counter()
    db.execute("BEGIN")
    try:
        db.execute("CREATE TEMP TABLE IF NOT EXISTS cache_keys_run(key TEXT PRIMARY KEY)")
        db.execute("DELETE FROM cache_keys_run")
        with open(spill, "wb") as sink:
            while True:
                page = st.chunk_page_with_path(offset, batch)
                if not page:
                    break
                slots: list[npt.NDArray[np.float32] | None] = []
                texts: list[str] = []
                miss: list[tuple[int, str]] = []
                for idx, (chunk_id, path, body) in enumerate(page):
                    embedded = emb.chunk_input(path, body)
                    key = blake3.blake3((salt + embedded).encode()).hexdigest()
                    row = db.execute(
                        "SELECT vec FROM chunk_vectors WHERE key=? AND model_id=? AND dim=?",
                        (key, model_id, dim),
                    ).fetchone()
                    rowids.append(chunk_id)
                    db.execute(
                        "INSERT OR IGNORE INTO cache_keys_run(key) VALUES (?)", (key,)
                    )
                    if row is None:
                        stats.misses += 1
                        miss.append((idx, key))
                        slots.append(None)
                        texts.append(embedded)
                        continue
                    blob = row[0]
                    if not isinstance(blob, bytes) or len(blob) != dim * 4:
                        raise CommandError(
                            f"chunk_vectors row for key {key} is "
                            f"{len(blob) if isinstance(blob, bytes) else 'not'} bytes, "
                            f"expected {dim * 4} — cache corrupt; delete <root>/egr "
                            "or run `egr index --force`",
                            hint="run `egr index --force` to rebuild the cache",
                        )
                    stats.hits += 1
                    slots.append(np.frombuffer(blob, dtype="<f4").astype(np.float32))
                if texts:
                    started = time.perf_counter()
                    vecs = emb.embed_batch(texts)
                    embed_ns += time.perf_counter() - started
                    stats.embed_calls += 1
                    stats.embedded += len(vecs)
                    if len(vecs) != len(texts):
                        raise CommandError(
                            f"embedder returned {len(vecs)} vectors for "
                            f"{len(texts)} texts"
                        )
                    for vec, (idx, key) in zip(vecs, miss):
                        v = np.asarray(vec, dtype=np.float32).reshape(-1)
                        if v.size != dim:
                            raise CommandError(
                                f"embedder returned a {v.size}-dim vector, expected "
                                f"{dim}"
                            )
                        db.execute(
                            "INSERT OR REPLACE INTO chunk_vectors(key,model_id,dim,vec) "
                            "VALUES (?,?,?,?)",
                            (key, model_id, dim, v.astype("<f4").tobytes()),
                        )
                        slots[idx] = v
                # An empty slot here is a logic bug, not a runtime condition:
                # writing the page anyway would silently misalign EGR2 row i.
                buf = bytearray()
                for slot in slots:
                    if slot is None:
                        raise CommandError(
                            "internal error: page row left without a vector"
                        )
                    buf += slot.astype("<f4").tobytes()
                sink.write(bytes(buf))
                offset += len(page)
                if progress is not None:
                    progress(offset, total)
            sink.flush()
            os.fsync(sink.fileno())
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    try:
        _finish_vectors(st, dim, rowids, spill)
    finally:
        try:
            spill.unlink()
        except OSError:
            pass
    # Stale rows: a key this run never touched is content that was edited,
    # deleted, or re-keyed by a ceremony change. `drop` does NOT prune — a
    # dropped file's vectors should survive a re-index (§9.1).
    cursor = db.execute(
        "DELETE FROM chunk_vectors WHERE key NOT IN (SELECT key FROM cache_keys_run)"
    )
    stats.pruned = cursor.rowcount if cursor.rowcount > 0 else 0
    stats.embed_ms = int(embed_ns * 1000)
    stats.vectors_ms = max(
        0, int((time.perf_counter() - t_vectors) * 1000) - stats.embed_ms
    )
    return stats


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------


def _is_tty(stream: TextIO) -> bool:
    probe = getattr(stream, "isatty", None)
    return bool(probe()) if callable(probe) else False


def _note_to(err: TextIO) -> Callable[[str], None]:
    """A one-line stderr note, shaped for ``open_embedder(note=...)``."""

    def note(text: str) -> None:
        err.write(f"egr: {text}\n")

    return note


def _read_marker(root: Path) -> str | None:
    """The EXISTING index's ``meta.runtime``, ``None`` when it has none.

    ``None`` means two different things to the caller, and both resolve the
    same way: a pre-marker index is treated as ort (``runtime_gate.LEGACY``),
    and so is one with no marker. A read failure PROPAGATES: an index that
    cannot be read is not a fresh index, and guessing a runtime for it would
    pick a population for a file nobody can inspect. ``index --force`` does not
    call this — its park removes the old marker, so the rebuild resolves fresh.
    """
    try:
        st = store.Store.open_existing(root)
    except (store.StoreError, sqlite3.Error, OSError) as exc:
        raise CommandError(
            f"read existing index {root / 'egr' / 'index.db'}: {exc}",
            hint="rebuild it with `egr index --force`, or inspect it with `egr status`",
        ) from exc
    if st is None:
        return None
    with st:
        try:
            return runtime_gate.parse_marker(st.get_meta("runtime"))
        except (store.StoreError, sqlite3.Error, OSError) as exc:
            raise CommandError(
                f"read runtime from {root / 'egr' / 'index.db'}: {exc}",
                hint="rebuild it with `egr index --force`",
            ) from exc


def run(
    *,
    target: Path,
    root: Path,
    force: bool,
    no_ignore: bool,
    backend: str,
    runtime: str | None,
    no_daemon: bool,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    """One full index run. Returns the exit code (0); failures raise.

    ``target`` is expected canonical (the CLI resolves it) and ``root`` is
    where ``<root>/egr`` lives — the target itself unless ``--root`` said
    otherwise.
    """
    started = time.perf_counter()
    collect_ns = 0.0

    # N7: the target is validated before any destructive action.
    t = time.perf_counter()
    stats = walk.FileStats()
    files = walk.collect_files(root, target, stats, no_ignore)
    # Belt and suspenders: the walk already excluded these; the retain is the
    # second line of defence for a direct-file target (`egr index target/x.rs`).
    files = [
        f
        for f in files
        if not walk.is_noise_dir(f)
        and not walk.under_index_dir(root, f)
        and not f.is_relative_to(target / "target")
    ]
    collect_ns += time.perf_counter() - t

    doc_title = os.environ.get("EGR_DOC_TITLE", "file")

    # The runtime is decided ONCE, here, before anything is written. An existing
    # index's marker is the authority (`runtime_gate.effective` refuses a
    # contradicting pin with the oracle's message); only a fresh index resolves
    # against the daemon, and only `--force` refreshes one (its park removes the
    # old marker AND the runtime-blind embedding cache, so a rebuild cannot
    # reuse the other population's rows).
    seated: str | None = runtime
    if not force:
        marker = _read_marker(root)
        if marker is not None or (root / "egr" / "index.db").is_file():
            seated = runtime_gate.effective(marker, runtime)

    emb = open_embedder(
        backend,
        runtime=seated,
        no_daemon=no_daemon,
        doc_title=doc_title,
        note=None if quiet else _note_to(err),
    )
    kind = Kind.from_model_id(emb.model_id)
    # One digest per run: every file this run writes shares it, so the skip
    # comparison stays O(1) hashing per run rather than per file.
    digest = ceremony.document_digest(kind)
    token_limit = preflight(
        backend, chunker.chunk_max_chars(), via_daemon=emb.via_daemon
    )
    salt = cache_salt(backend, token_limit)

    parked: _Parked | None = None
    if force:
        parked = park(root, quiet=quiet, err=err)
    t = time.perf_counter()
    try:
        st = Store.open(root, emb.model_id, emb.dim)
    except StoreError as exc:
        if parked is not None:
            parked.__exit__()  # restore now: the message must name the cause
        raise CommandError(
            "index --force could not open the new index; the previous index was "
            f"restored: {exc}"
            if force
            else f"open index: {exc}"
        ) from exc
    store_open_ms = int((time.perf_counter() - t) * 1000)

    t_loop = time.perf_counter()
    show_progress = not json_mode and not quiet and _is_tty(err)
    total_files = len(files)
    done_files = 0
    chunk_total = st.count() if show_progress else 0

    try:
        # Second read of the same gate, after the store is open: another process
        # may have written a marker between `_read_marker` and here, and that
        # race must refuse rather than append to a population this run did not
        # choose (index.rs:141 does the same SELECT). Inside this try, so the
        # park is restored before the refusal escapes.
        try:
            stored = st.get_meta("runtime")
        except (StoreError, sqlite3.Error) as exc:
            raise CommandError(f"read index runtime: {exc}") from exc
        if stored is not None and emb.runtime != "stub":
            runtime_gate.effective(stored, emb.runtime)

        for path in files:
            try:
                loaded = walk.indexable(path, stats)
            except walk.WalkError as exc:
                # Rust treats an unreadable file the walk named as fatal, with
                # the path in the message; an uncounted quiet skip would lose a
                # file and nobody would know which.
                raise CommandError(
                    str(exc), hint="check the path exists and is readable"
                ) from exc
            if loaded is None:
                continue
            text, meta = loaded
            file_hash = store.hash_text(text)
            fmtime = int(meta.st_mtime)
            fpath = str(path)
            if st.file_unchanged(fpath, meta.st_size, fmtime, file_hash, digest):
                stats.unchanged += 1
                continue
            rows = [
                ChunkRow(
                    path=fpath,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    hash=store.hash_text(c.text),
                    body=c.text,
                )
                for c in chunker.chunk(text)
            ]
            removed, inserted = st.replace_file(
                fpath, meta.st_size, fmtime, file_hash, digest, rows
            )
            chunk_total = chunk_total - removed + inserted
            stats.updated += 1
            done_files += 1
            if show_progress:
                err.write(
                    f"\r  scanning {done_files}/{total_files} files "
                    f"({chunk_total} chunks)      "
                )
                err.flush()
        if show_progress:
            err.write(
                f"\r  scanning {total_files}/{total_files} files — "
                f"{stats.unchanged} changed, {stats.updated} new      \n"
            )
            err.flush()

        # Prune only under this target's scope: indexing one subdirectory must
        # not delete the rest of the index.
        stats.pruned = st.prune_missing_under(str(target))
        query_task = os.environ.get("EGR_QUERY_TASK")
        st.set_meta("query_task", "code retrieval" if query_task is None else query_task)
        # The runtime that ACTUALLY produced these vectors, written before the
        # vector rebuild (the oracle's order, index.rs:133). A crash between
        # here and the rename leaves the marker equal to the population already
        # in vectors.bin, because a non-force run cannot change runtime; the
        # reverse order would leave burn vectors under no marker, which rule 3
        # reads as ort. The stub writes nothing: it hashes text, no runtime
        # produced these rows, and "stub" would be an unparseable marker to both
        # this gate and the oracle (a corrupt-index refusal, and a meta-row
        # drift against tests/fixtures/index_stub_probe.json).
        if emb.runtime != "stub":
            st.set_meta("runtime", emb.runtime)

        # `walk` is the sum of its three stretches (collect, file loop, prune),
        # NOT the span from the first to the last: the model attach and the
        # store open sit between them in program order and billing them to the
        # walk is what made the old single `seconds` untrustworthy.
        walk_ns = collect_ns + (time.perf_counter() - t_loop)

        last_print = [0.0]
        t_vec = time.perf_counter()

        def progress(done: int, total: int) -> None:
            now = time.perf_counter()
            if now - last_print[0] < 1.0 and done < total:
                return
            last_print[0] = now
            pct = 100.0 if total == 0 else min(100.0, done / total * 100.0)
            elapsed = now - t_vec
            eta = ""
            if 0 < done < total:
                eta = f" eta {(total - done) * (elapsed / done):.0f}s"
            err.write(f"\r  embedding {done}/{total} chunks ({pct:.0f}%){eta}      ")
            err.flush()

        cache = _rebuild_vectors_cached(
            st,
            emb,
            salt=salt,
            progress=progress if show_progress else None,
        )
        # Every chunk row is committed and `vectors.bin` is replaced: only now
        # is the old index genuinely superseded, so only now may the park go.
        if parked is not None:
            parked.commit()
            parked = None
        if show_progress:
            err.write(
                f"\r  embedding done: {st.count()} chunks in "
                f"{time.perf_counter() - t_vec:.1f}s            \n"
            )
            err.flush()

        chunks = st.count()
        seconds = time.perf_counter() - t_loop
        timings = {
            "walk": int(walk_ns * 1000),
            "embed": cache.embed_ms,
            "vectors": cache.vectors_ms,
            "embedder_load": 0,
            "session_load": 0,
            "tokenizer_load": 0,
            "store_open": store_open_ms,
            "daemon": emb.daemon_ms,
            "fallback_pages": 0,
            "via_daemon": emb.via_daemon,
            "total": int((time.perf_counter() - started) * 1000),
        }
        if json_mode:
            out.write(
                encode_json(
                    {
                        "root": str(root),
                        "files_seen": stats.seen,
                        "files_updated": stats.updated,
                        "files_unchanged": stats.unchanged,
                        "chunks": chunks,
                        "seconds": round(seconds, 2),
                        "model": emb.model_id,
                        "pruned": stats.pruned,
                        "cache_hits": cache.hits,
                        "cache_misses": cache.misses,
                        "cache_pruned": cache.pruned,
                        "embed_calls": cache.embed_calls,
                        "truncated": emb.truncated,
                        "timings_ms": timings,
                        "skipped": {
                            "binary": stats.binary,
                            "too_big": stats.too_big,
                            "non_utf8": stats.non_utf8,
                            "failed": stats.failed,
                        },
                    }
                )
                + "\n"
            )
        else:
            loss = (
                f" | {emb.truncated} truncated" if emb.truncated > 0 else ""
            )
            err.write(
                f"indexed: {stats.updated + stats.unchanged} of {stats.seen} files | "
                f"{stats.skip_summary()} | {chunks} chunks | {seconds:.1f}s | "
                f"cache {cache.hits} hit / {cache.misses} new | "
                f"model={emb.model_id}{loss}\n"
            )
            if not quiet:
                err.write(
                    f"timings: walk={timings['walk']} embed={timings['embed']} "
                    f"vectors={timings['vectors']} "
                    f"embedder_load={timings['embedder_load']} "
                    f"store_open={timings['store_open']} daemon={timings['daemon']} "
                    f"fallback_pages={timings['fallback_pages']} "
                    f"via_daemon={timings['via_daemon']} total={timings['total']}\n"
                )
        if emb.truncated > 0:
            # Unreachable with the shipped caps (20000 chars < every model's
            # token ceiling at the measured floor), so a nonzero count here is a
            # real signal, not noise: say so instead of writing an index whose
            # vectors silently lost text.
            err.write(
                f"warning: {emb.truncated} texts were truncated by the model's token "
                "cap; lower --chunk-max-chars to make the index lossless\n"
            )
        for line in stats.warnings:
            err.write(line + "\n")
        for line in stats.skip_warnings():
            if not quiet:
                err.write(line + "\n")
        return 0
    finally:
        if parked is not None:
            parked.__exit__()
        st.close()
