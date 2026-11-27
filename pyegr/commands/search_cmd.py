"""``egr search``: the indexed hybrid search verb and its CLI-side helpers.

Moved verbatim out of ``pyegr/cli.py`` (2026-11-26). The split is at the module
boundary the file already drew: everything here turns argv into a
:class:`~pyegr.search.SearchIndex` call and the result into the oracle's JSON
envelope; the ranking itself lives in :mod:`pyegr.search`.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO, cast

import numpy as np
import numpy.typing as npt

from .. import ceremony, errors
from ..ceremony import Kind
from ..daemon import Daemon
from ..errors import CommandError, EmptyQueryError, NotIndexedError
from ..render import parse_detail, render_search_human
from ..search import (
    SearchError,
    SearchIndex,
    SearchResult,
    SearchTimings,
    to_json,
)
from ..store import Store, StoreError
from ..stub_embedder import query_vector
from .shared import _check_usize, _clamp_k, _ms_since, no_daemon_requested


def _cmd_search(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    no_daemon = no_daemon_requested(ns)
    started = time.perf_counter()
    k = _clamp_k(ns.k, err)
    detail = parse_detail(ns.detail)
    if bool(ns.show):
        err.write(
            "warning: --show is deprecated; use --detail full "
            "(snippet adds a 160-char match line per hit)\n"
        )
        detail = "full"
    _check_usize("--per-file", ns.per_file)

    vector_weight = _search_weight(
        "--vector-weight", "EGR_VECTOR_WEIGHT", getattr(ns, "vector_weight", None), err
    )
    lexical_weight = _search_weight(
        "--lexical-weight", "EGR_LEXICAL_WEIGHT", getattr(ns, "lexical_weight", None), err
    )

    # The oracle checks the query before the index: an empty query is a caller
    # bug, not "no results", and it must never reach the store.
    if ns.query.strip() == "":
        raise EmptyQueryError("empty query — provide search terms")
    if vector_weight <= 0.0 and lexical_weight <= 0.0:
        raise CommandError("--vector-weight and --lexical-weight are both 0 — nothing can match")
    if not (root / "egr" / "index.db").is_file():
        raise NotIndexedError(f"not indexed: {root} — run `egr index <path>` first")

    t_store = time.perf_counter()
    model_id, dim, db_count, index_task, index_runtime = _open_index_meta(root)
    store_open_ms = _ms_since(t_store)

    runtime = _search_runtime(ns, index_runtime)
    _check_model_gate(model_id, dim, ns)
    query_task = ns.query_task or os.environ.get("EGR_QUERY_TASK") or "code retrieval"
    if index_task is not None and index_task != query_task:
        # Not an error (mixed use is legitimate), but silent recall loss is not
        # (SPEC §7.3): the index was embedded under a different query task.
        err.write(
            f"warning: query task {query_task!r} differs from the index's recorded "
            f"{index_task!r} — the index was embedded under that task; mixed use is "
            "allowed but may change recall\n"
        )

    qvec: npt.NDArray[np.float32] | None = None
    query_embed_ms = 0
    via_daemon = False
    if vector_weight > 0.0:
        t_query = time.perf_counter()
        qvec, via_daemon = _query_vector(
            ns,
            model_id=model_id,
            dim=dim,
            runtime=runtime,
            query_task=query_task,
            no_daemon=no_daemon,
            err=err,
        )
        query_embed_ms = _ms_since(t_query)

    # T6/S8: `--path` resolves against `--root` and canonicalizes; a vanished
    # scope is an empty result set with a warning, never an error. Resolved
    # AFTER the query embed because the oracle measures it there (its early
    # return still carries `query_embed`), and both legs then see the scope.
    scope: str | None = None
    if ns.path is not None:
        scope = _canonical_scope(str(ns.path), root)
        if scope is None:
            err.write(f"warning: --path {ns.path} not accessible — returning no results\n")
            _emit_search(
                to_json(
                    SearchResult(
                        query=ns.query,
                        k=k,
                        files=0,
                        suppressed_same_file=0,
                        timings=SearchTimings(
                            store_open=store_open_ms,
                            query_embed=query_embed_ms,
                            via_daemon=via_daemon,
                            total=_ms_since(started),
                        ),
                    )
                ),
                detail,
                json_mode=json_mode,
                out=out,
            )
            return 0

    try:
        with SearchIndex.open_root(root) as index:
            result = index.search(
                ns.query,
                qvec,
                k=k,
                per_file=ns.per_file,
                vec_weight=vector_weight,
                lex_weight=lexical_weight,
                detail=detail,
                scope=scope,
            )
            # The CLI-owned half of the stage split: everything the search core
            # cannot see. `total` is taken before rendering, exactly like the
            # oracle's (emit time is not in it).
            result = replace(
                result,
                timings=replace(
                    result.timings,
                    store_open=store_open_ms,
                    query_embed=query_embed_ms,
                    via_daemon=via_daemon,
                    total=_ms_since(started),
                ),
            )
            document = _search_document(result, index)
    except (SearchError, StoreError, sqlite3.Error) as exc:
        raise CommandError(str(exc)) from exc

    _emit_search(document, detail, json_mode=json_mode, out=out)
    return 0


def _canonical_scope(raw: str, root: Path) -> str | None:
    """`--path` as a canonical absolute path, or None when it is inaccessible.

    A relative scope resolves against `--root`, not the cwd (T6). The oracle
    canonicalizes, so a path that does not exist is a warning plus an empty
    result set (S8), never an error. The scope is NOT required to be under the
    root: an existing outside path canonicalizes and then matches no chunk, so
    the answer is `results: []` at exit 0 — same shape as any empty fusion.
    """
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        return str(candidate.resolve(strict=True))
    except OSError:
        return None


def _emit_search(
    document: dict[str, Any], detail: str, *, json_mode: bool, out: TextIO
) -> None:
    """One emission point for both the normal and the vanished-scope return."""
    if json_mode:
        out.write(errors.encode_json(document) + "\n")
    else:
        out.write(render_search_human(document, detail))


def _search_weight(
    flag: str, env_key: str, flag_value: float | None, err: TextIO
) -> float:
    """One fusion weight: flag, then env, then 1.0; clamped 0..=4.

    The flag path is the config layer's (already validated); the env path is
    hand-edited, so an unparseable value warns and keeps the default rather
    than failing the search (``src/commands/search.rs::weight``).
    """
    if flag_value is not None:
        raw: float = flag_value
    else:
        text = os.environ.get(env_key)
        if text is None:
            return 1.0
        try:
            raw = float(text)
        except ValueError:
            err.write(f"warning: {env_key}={text!r} is not a number — using default 1\n")
            return 1.0
    clamped = min(4.0, max(0.0, raw))
    if clamped != raw:
        err.write(f"warning: {flag} clamped {raw} -> {clamped}\n")
    return clamped


def _search_runtime(ns: argparse.Namespace, recorded: str | None) -> str:
    """The runtime the QUERY must be embedded on: the index's own.

    Burn-f32 and ort-int8 are ~0.95 cosine apart, so a query embedded on a
    different runtime than the documents is a wrong answer that still looks
    plausible. The index marker is therefore the authority; an explicit pin that
    contradicts it is refused by name rather than served.

    A legacy index has no marker and reads as ``ort``: every index built before
    the marker existed was written by the ort seat, with the one residual that a
    burn-built legacy index is indistinguishable.
    """
    within = recorded or "ort"
    explicit = getattr(ns, "infer_runtime", None) or os.environ.get("EGR_INFER_RUNTIME")
    if explicit:
        pinned = str(explicit)
        if pinned != within:
            raise CommandError(
                f"this index was built on runtime '{within}', but --infer-runtime "
                f"{pinned} asks for '{pinned}': the two produce different vectors, so "
                "a query on one cannot be compared with documents from the other",
                hint=f"drop the pin (the index's own runtime is used), or "
                f"`egr index --force --infer-runtime {pinned}` to rebuild it on "
                f"'{pinned}'",
            )
        return pinned
    return within


def _open_index_meta(root: Path) -> tuple[str, int, int, str | None, str | None]:
    """``(model_id, dim, chunk_count, query_task, runtime)`` from the index meta.

    ``Store.open_existing`` is the read path (constraint 7): it never creates
    ``<root>/egr/``, and the model/dim gate is applied here instead of through
    ``Store.open`` so the message can name the flag that disagreed.
    """
    try:
        store = Store.open_existing(root)
    except (StoreError, sqlite3.Error) as exc:
        raise CommandError(f"open index {root / 'egr' / 'index.db'}: {exc}") from exc
    if store is None:
        raise NotIndexedError(f"not indexed: {root} — run `egr index <path>` first")
    with store:
        try:
            model_id, dim_text = store.stored_backend()
            count = store.count()
            task = store.get_meta("query_task")
            runtime = store.get_meta("runtime")
            meta = store.vec_meta()
        except (StoreError, sqlite3.Error) as exc:
            raise CommandError(f"read index {root}: {exc}") from exc
    if count == 0:
        raise CommandError("index empty — run `egr index <path>` first")
    if meta.count != count:
        raise CommandError(
            f"index inconsistent: DB has {count} chunks, vector file has {meta.count} "
            "— rerun `egr index`"
        )
    try:
        dim = int(dim_text)
    except ValueError as exc:
        raise CommandError(
            f"index meta dim {dim_text!r} is not a number (corrupt index?)"
        ) from exc
    return model_id, dim, count, task, runtime


def _check_model_gate(model_id: str, dim: int, ns: argparse.Namespace) -> None:
    """Refuse to search an index with a different model family than asked for.

    The index's own ``model_id`` is the hashed artifact identity (weights +
    tokenizer, SPEC §2.5) and Python cannot recompute it, so the request always
    carries the id the index recorded. What can still disagree is the *family*
    the caller named, and then the honest answer is the oracle's swap gate.
    """
    requested = getattr(ns, "embedder", None) or os.environ.get("EGR_EMBEDDER")
    if requested is None or requested == "auto" or model_id.startswith(requested):
        return
    raise CommandError(
        f"index built with model '{model_id}' dim {dim}; refusing to mix with "
        f"--embedder {requested}. Run `egr index --force` against the same root to "
        "rebuild.",
        hint="re-run `egr index --force` to rebuild with the current model",
    )


def _query_vector(
    ns: argparse.Namespace,
    *,
    model_id: str,
    dim: int,
    runtime: str,
    query_task: str,
    no_daemon: bool,
    err: TextIO,
) -> tuple[npt.NDArray[np.float32], bool]:
    """Embed the query for the index's model, through the daemon when needed.

    Returns `(vector, via_daemon)`. `via_daemon` is the `timings_ms` key: the
    oracle reports whether a socket served the embed, and for the stub it is
    always False here because the stub needs no daemon — its query ceremony is
    identity, so `pyegr.stub_embedder` is the same function the indexer used
    (already parity-gated by the committed search golden). A real model's query
    text is ceremony-decorated CLIENT side — the daemon must see exactly the
    string the §9.1 cache key was built from.
    """
    kind = Kind.from_model_id(model_id)
    if kind is Kind.Stub:
        return query_vector(ns.query), False
    if no_daemon:
        # The one-shot child `egr-gpu --oneshot` answers Score only; the Rust
        # front end embeds in-process here because it links ort. Reported, not
        # faked and not silently ignored: this front end has no embedder to
        # fall back to, so the honest answer is the missing capability.
        raise CommandError(
            f"--no-daemon cannot embed the query with '{model_id}': the one-shot "
            "child (`egr-gpu --oneshot`) answers Score only, and this front end has "
            "no in-process embedder",
            hint="start a daemon (`egr serve --detach`), search a stub index with "
            "`--embedder stub`, or pass `--vector-weight 0` for the lexical leg alone",
        )
    text = ceremony.query(kind, query_task, ns.query)
    daemon = Daemon.default()
    # Spawn-then-attach, as the Rust front end does; a query embed on a cold box
    # should cost a second, not fail. `EGR_NO_DAEMON` never reaches here (the
    # vector leg is refused above when it is set and there is no child embedder).
    daemon.ensure_running()
    ping = daemon.ping()
    if not ping.can_serve(model_id, runtime):
        held = ", ".join(ping.servable_labels()) or "nothing"
        raise CommandError(
            f"socket {daemon.socket_path} cannot serve model '{model_id}' on {runtime}; "
            f"it holds: {held}",
            hint="start a daemon that can load that model (`egr serve`), or search "
            "the Rust oracle instead",
        )
    reply = daemon.embed((text,), kind="query", model_id=model_id, runtime=runtime)
    if reply.dim != dim:
        raise CommandError(
            f"daemon answered dim {reply.dim}, expected {dim} for '{model_id}' — "
            "the daemon's model does not match the index",
            hint="check `egr status` and restart the daemon with the index's model",
        )
    if reply.truncated:
        if not getattr(ns, "allow_truncation", False):
            raise CommandError(
                "the query was cut by the daemon's token cap — it would search for a "
                "different string than you typed (§9.8)",
                hint="pass --allow-truncation to accept the cut, or shorten the query",
            )
        err.write(f"warning: daemon truncated the query ({reply.truncated} text)\n")
    return np.asarray(reply.vectors[0], dtype=np.float32), True


def _search_document(result: SearchResult, index: SearchIndex) -> dict[str, Any]:
    """The oracle's hit objects, in the oracle's key order, plus freshness.

    ``pyegr.search.to_json`` is the ported writer; it deliberately omits
    ``stale``/``indexed_mtime`` and this command needs them, because
    ``render_search_human`` refuses a hit that cannot prove its citation is
    still there. One ``stat`` per emitted row, compared in whole seconds
    (``src/freshness.rs``). ``match`` and ``body`` are copied through where the
    detail level produced them, in the position the oracle emits them.
    """
    document = cast(dict[str, Any], to_json(result))
    hits = cast(list[Any], document["results"])
    index_ids = [hit.chunk_id for hit in result.results]
    facts: dict[int, tuple[int, int]] = {}
    if index_ids:
        placeholders = ",".join("?" * len(index_ids))
        rows = index.conn.execute(
            f"SELECT id, mtime, size FROM chunks WHERE id IN ({placeholders})", index_ids
        ).fetchall()
        facts = {int(row[0]): (int(row[1]), int(row[2])) for row in rows}
    rebuilt: list[dict[str, Any]] = []
    for hit, raw in zip(result.results, hits):
        indexed_mtime, indexed_size = facts.get(hit.chunk_id, (0, 0))
        stale = _freshness(hit.path, indexed_mtime, indexed_size)
        entry: dict[str, Any] = {
            "rank": raw["rank"],
            "path": raw["path"],
            "line": raw["line"],
            "line_end": raw["line_end"],
            "stale": stale,
            "indexed_mtime": indexed_mtime,
            "legs": raw["legs"],
            "cosine": raw["cosine"],
            "bm25": raw["bm25"],
            "rrf": raw["rrf"],
        }
        if "match" in raw:
            entry["match"] = raw["match"]
        if "body" in raw:
            entry["body"] = raw["body"]
        rebuilt.append(entry)
    document["results"] = rebuilt
    return document


def _freshness(path: str, indexed_mtime: int, indexed_size: int) -> str:
    """One citation's verdict: fresh / changed / deleted / unknown.

    mtime is compared in whole seconds because the index stores unix seconds;
    full precision would call every file written inside one second `changed`.
    A stat that fails for anything but absence is `unknown`, never `fresh`
    (SPEC §2.6: no claim the facts cannot back).
    """
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return "deleted"
    except OSError:
        return "unknown"
    if int(info.st_mtime) == indexed_mtime and info.st_size == indexed_size:
        return "fresh"
    return "changed"
