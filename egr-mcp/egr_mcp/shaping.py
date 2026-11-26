"""Pure JSON-to-return-value mapping for the egr MCP tools.

Every function here takes the dict that ``egr --json`` printed and returns the
dict an MCP tool returns. No subprocess, no file I/O, no MCP import — which is
why this module is the cheapest part of the package to test, and why the
boundary rules live here in one place instead of being spread through prose.

The rule these functions obey: **select keys, truncate for display, drop what
cannot be used honestly**. They never rank, merge legs, re-score, reorder, or
invent a field the binary did not print. If a field is absent from the binary's
output it stays absent (or ``None``) here — a fabricated default is a lie the
field existed to prevent.
"""

from __future__ import annotations

from typing import Any

#: Hard cap on ``body`` text length (characters) for ``detail="full"``.
#: One tool result must never be able to blow up the caller's context.
BODY_CHAR_LIMIT = 2000


# ----------------------------------------------------------------------
# Shared pieces: one definition of a hit's citation fields
# ----------------------------------------------------------------------


def _shape_match(match: Any) -> dict[str, Any] | None:
    """Select the snippet/match sub-object, or ``None`` when absent.

    ``quote`` is the verbatim source line and is the field an agent can quote
    without reading the file; ``text`` is a *rendering* (re-centred window,
    newlines flattened, ellipses added). ``locator`` says how strong the line's
    claim is: ``term`` (the lexical leg found it), ``occurrence`` (a token is
    really there but did not drive the ranking), ``preview`` (no token occurs —
    ``line`` is just the chunk start). ``synthetic`` is derived from
    ``locator`` by the binary, so the two can never disagree.
    """
    if not isinstance(match, dict):
        return None
    return {
        "line": match.get("line"),
        "text": match.get("text"),
        "synthetic": match.get("synthetic"),
        "quote": match.get("quote"),
        "quote_truncated": match.get("quote_truncated"),
        "locator": match.get("locator"),
    }


def _shape_body(hit: dict[str, Any]) -> dict[str, Any] | None:
    """Select and cap the chunk body for ``detail="full"``."""
    body = hit.get("body")
    if not isinstance(body, str):
        return None
    if len(body) > BODY_CHAR_LIMIT:
        return {"body": body[:BODY_CHAR_LIMIT], "truncated": True}
    return {"body": body, "truncated": False}


def _shape_timings(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Pass the binary's ``timings_ms`` through under the name ``timings``.

    An agent that cannot see that 1.8 s of a 2.0 s ``quick`` was the judge
    cannot tell a slow tree from a cold scorer, and the fleet tool answers
    only the daemon question. The object is passed through **verbatim** —
    never summed, rounded or recomputed here; the wrapper may expose cost, not
    produce it. Absent or non-object input yields ``None`` rather than zeroes,
    because an invented timing is a false statement about cost.
    """
    timings = raw.get("timings_ms")
    return timings if isinstance(timings, dict) else None


def _detail_parts(hit: dict[str, Any], detail: str) -> dict[str, Any]:
    """The detail-gated keys shared by ``search`` and ``quick``."""
    extra: dict[str, Any] = {}
    if detail in ("snippet", "full"):
        match = _shape_match(hit.get("match"))
        if match is not None:
            extra["match"] = match
    if detail == "full":
        body = _shape_body(hit)
        if body is not None:
            extra.update(body)
    return extra


# ----------------------------------------------------------------------
# egr search (index-backed)
# ----------------------------------------------------------------------


def shape_search_results(
    raw: dict[str, Any], k: int, detail: str = "snippet"
) -> dict[str, Any]:
    """Map ``egr search --json`` onto the tool's return value.

    ``rrf`` is dropped entirely (see README "Why ``rrf`` was removed"): its
    magnitude is meaningless and anti-correlated with relevance — only its
    ordering carries information, and that is already carried by ``rank`` and
    the array order. ``score`` is dropped with it; there is no migration path,
    because a migration preserves the trap.

    Kept per hit: ``rank``, ``path``, ``line``, ``line_end``, ``stale``,
    ``indexed_mtime``, ``legs``, ``cosine``, ``bm25``; ``match`` when detail is
    snippet/full; ``body`` + ``truncated`` when detail is full. The run's
    ``timings_ms`` becomes ``timings`` verbatim (see :func:`_shape_timings`).

    ``stale``/``indexed_mtime`` are passed through unchanged rather than
    defaulted: a missing value must read as *unknown to this wrapper*, not as
    ``"fresh"`` — inventing freshness is exactly the lie the field exists to
    prevent.
    """
    if raw.get("no_results"):
        # Legacy binary (<= 0.5.x) printed the literal text `no results` for a
        # --path filter that matched nothing; client.run_egr turns that into
        # {"no_results": true}. Current builds print real JSON with an empty
        # results array, so this branch is compatibility, not the main path.
        return {
            "query": raw.get("query"),
            "k": k,
            "results": [],
            "note": (
                "egr reported 'no results'. Likely cause: the --path filter "
                "matched no accessible files under this root; drop the "
                "filter or check the path. If the index itself is empty, "
                "run the index tool first."
            ),
        }
    results: list[dict[str, Any]] = []
    for hit in raw.get("results", []):
        item: dict[str, Any] = {
            "rank": hit.get("rank"),
            "path": hit.get("path"),
            "line": hit.get("line"),
            "line_end": hit.get("line_end"),
            "stale": hit.get("stale"),
            "indexed_mtime": hit.get("indexed_mtime"),
            "legs": hit.get("legs"),
            "cosine": hit.get("cosine"),
            "bm25": hit.get("bm25"),
        }
        item.update(_detail_parts(hit, detail))
        results.append(item)
    return {
        "query": raw.get("query"),
        "k": raw.get("k", k),
        "files": raw.get("files"),
        "suppressed_same_file": raw.get("suppressed_same_file"),
        "timings": _shape_timings(raw),
        "results": results,
    }


# ----------------------------------------------------------------------
# egr quick (index-free)
# ----------------------------------------------------------------------


def shape_quick_results(
    raw: dict[str, Any], k: int, detail: str = "snippet"
) -> dict[str, Any]:
    """Map ``egr quick --json`` onto the tool's return value.

    Two things differ from ``search`` and both are load-bearing:

    * There is **no** ``stale``/``indexed_mtime``. ``quick`` reads the bytes
      during this call, so freshness is true by construction and the keys do
      not exist. They are not synthesised here.
    * ``cosine`` is **not** bounded 0..1. It is whatever the stage-2 judge
      produced, named by ``cosine_source``: ``"rerank"`` is the hs1
      cross-encoder's logit (unbounded, often negative, comparable only within
      one query's hits), ``"rerank_cosine"`` is ``--judge embedder``'s cosine
      (bounded 0..1). ``cosine_source`` is therefore part of the contract:
      without it a negative number reads as a broken cosine.

    ``mode``, ``judge`` and ``est_seconds`` are kept because they are what make
    the hits readable (did rerank run, which scorer produced ``cosine``, what
    the run projected before starting). ``timings_ms`` is kept too, as
    ``timings``: it is the only place a caller can see that most of a run was
    ``judge`` (the hs1 forward, cold-load included) rather than the walk, and
    ``est_seconds`` is a projection while ``timings.total`` is the measurement.
    """
    results: list[dict[str, Any]] = []
    for hit in raw.get("results", []):
        item: dict[str, Any] = {
            "rank": hit.get("rank"),
            "path": hit.get("path"),
            "line": hit.get("line"),
            "line_end": hit.get("line_end"),
            "legs": hit.get("legs"),
            "cosine": hit.get("cosine"),
            # Which scorer produced `cosine` — see the docstring. Never dropped.
            "cosine_source": hit.get("cosine_source"),
            "bm25": hit.get("bm25"),
        }
        item.update(_detail_parts(hit, detail))
        results.append(item)
    return {
        "query": raw.get("query"),
        "k": raw.get("k", k),
        "mode": raw.get("mode"),
        "judge": raw.get("judge"),
        "est_seconds": raw.get("est_seconds"),
        "timings": _shape_timings(raw),
        "files": raw.get("files"),
        "suppressed_same_file": raw.get("suppressed_same_file"),
        # Coverage: files quick could not read are named, not hidden.
        "skipped": raw.get("skipped"),
        "results": results,
    }


# ----------------------------------------------------------------------
# index / status / drop
# ----------------------------------------------------------------------


def shape_index_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Pass through the ``egr index`` summary (already the documented shape)."""
    return dict(raw)


def shape_status(raw: dict[str, Any], binary_version: str) -> dict[str, Any]:
    """Pass through ``egr status`` and add the queried binary version."""
    shaped = dict(raw)
    shaped["binary_version"] = binary_version
    return shaped


def shape_status_fleet(raw: dict[str, Any], binary_version: str) -> dict[str, Any]:
    """Map ``egr status --fleet --json`` onto the tool's return value.

    The binary emits ``{"fleet": [<daemon>, null, ...]}`` where a ``null`` entry
    is a socket node that exists but did not answer. Those are counted as
    ``not_answering`` rather than dropped: a wedged or stale daemon is exactly
    what this tool exists to surface, and silently omitting it would turn a
    fleet of two (one sick) into a healthy fleet of one.

    ``count`` is a row count for display, not a verdict — no health judgement
    is made here beyond what the binary reported.
    """
    entries = raw.get("fleet")
    if not isinstance(entries, list):
        entries = []
    daemons: list[dict[str, Any]] = []
    not_answering = 0
    for entry in entries:
        if not isinstance(entry, dict):
            not_answering += 1
            continue
        daemons.append(
            {
                "pid": entry.get("pid"),
                "uptime_s": entry.get("uptime_s"),
                "rss_mb": entry.get("rss_mb"),
                "requests_served": entry.get("requests_served"),
                "socket": entry.get("socket"),
                "residents": entry.get("residents"),
            }
        )
    return {
        "count": len(daemons),
        "not_answering": not_answering,
        "daemons": daemons,
        "binary_version": binary_version,
    }


def shape_drop(raw: dict[str, Any]) -> dict[str, Any]:
    """Pass through ``egr drop`` output (already the documented shape)."""
    return dict(raw)
