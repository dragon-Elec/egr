"""FastMCP stdio server exposing the ``egr`` CLI as five tools.

Run directly (``python -m egr_mcp.server``) or via the ``egr-mcp`` console
script; both speak MCP over stdio.

Five tools, and no more:

``quick``   index-free search over any tree — the first call for a foreign
            directory, because it needs no preparation at all
``search``  hybrid search over a tree that has been indexed
``index``   build/maintain the index ``search`` needs
``status``  per-root index state, or the daemon fleet with ``fleet=True``
``drop``    remove a path or the whole index

Structure: a frozen :class:`EgrClient` is created once at startup and closed
over by the tools — no other global mutable state. Every tool returns a dict
(FastMCP serialises it) and raises for user-facing failures, which FastMCP
turns into ``isError`` results. One error path (:func:`_fail`) renders the
binary's ``{"error":{message,hint}}`` so the hint always reaches the agent.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Literal

from fastmcp import FastMCP

from .client import (
    EgrBinaryMissingError,
    EgrCapabilityError,
    EgrClient,
    EgrError,
    EgrTimeoutError,
    EgrUsageError,
    EgrVersionError,
    ensure_capabilities_ok,
)

#: The one place the citation contract is written down. Both search tools
#: interpolate it into their docstring, because the docstring *is* the schema
#: an agent reads — a second copy would drift from this one.
_READING_HITS = """
    Reading a hit (the fields that make a citation checkable):
    - line..line_end is the CHUNK's span; a chunk can be ~120 lines, so `line`
      alone is the chunk start and can sit far from the matching text.
    - match.line is the line the SNIPPET is centred on — use it as the locator.
    - match.quote is the COMPLETE source line, copied verbatim (capped at 200
      chars, match.quote_truncated says when). This is the field to quote back
      at a user without reading the file; match.text is a rendering (re-centred,
      newlines flattened, ellipses added), not the file's characters.
    - match.locator is how strong that line's claim is: "term" = the lexical
      leg found this chunk, so the token is part of why it ranked;
      "occurrence" = a query token really occurs there but did NOT drive the
      ranking (treat it as a hint); "preview" = no token occurs at all and
      match.line is just the chunk start. Require "term" if a line must be
      the answer. match.synthetic is derived from this and always agrees.
    - legs shows which retrieval leg (vector / lexical) found the hit and its
      rank within that leg (null = that leg missed it). bm25 is
      corpus-relative: compare hits within one query, never across queries.
    - There is deliberately no fused confidence score.
"""

_DETAIL_DOC = """
    detail levels (measured cost at k=10):
    - "paths" (~1 KB): rank/line-range/leg evidence only — the cheap list for
      mapping a topic across files.
    - "snippet" (default, ~2 KB): adds match, the one call to judge a hit
      before reading more.
    - "full" (~19 KB): adds the whole chunk body, capped at 2000 chars with a
      "truncated" flag — only when a hit is already judged worth reading.
"""

#: The two tools' schema prose, built from the shared pieces above so the
#: citation contract has exactly one definition.
#:
#: These are passed as ``description=`` rather than written as docstrings
#: because an **f-string is not a docstring**: the previous ``f"""..."""`` form
#: interpolated ``_DETAIL_DOC``/``_READING_HITS`` inline and left
#: ``quick.__doc__`` and ``search.__doc__`` both ``None``, so fastmcp published
#: two tools with no description at all (measured against fastmcp 4.2.4:
#: ``list_tools()["quick"].description is None``). A documented contract that
#: never reaches the agent is the same bug class as a knob that does nothing.
_QUICK_DOC = (
    """Semantic search over a tree that has NEVER been indexed.

    This is the no-preparation path: no index, no daemon state, nothing
    written to disk. Call it first on any directory you have not indexed —
    it walks, chunks, ranks and returns in one shot. Use `search` instead
    when the tree is already indexed and you want the cheap incremental
    path; use `index` first only if you expect to query the same tree
    repeatedly.

    Requires `path` (a file or folder). Cost is bounded by the binary's
    own --budget (default 10 s) before it embeds anything, so a run that
    would be slow refuses rather than crawling.

    Unlike `search`, hits carry NO stale/indexed_mtime: the bytes were read
    during this call, so they are current by construction. `cosine` here is
    NOT bounded 0..1 — `cosine_source` says what produced it: "rerank" is
    the hs1 cross-encoder's logit (unbounded, often negative, comparable
    only within this query's hits), "rerank_cosine" is --judge embedder's
    cosine (0..1). Always read cosine together with cosine_source.

    judge: "hs1" (cross-encoder; the binary's default and the better
    ranking) or "embedder" (cosine rollback). Omit to use the default.

    per_file (default 1, 0 means UNLIMITED) is the STRICT cap on hits per
    distinct path: later chunks of a repeated file are DROPPED, not
    backfilled, so the top-k stays k distinct answers. This differs from
    `search` (default 3, backfilled) on purpose — a never-seen tree's
    second chunk of an already-listed file spends a slot better used
    elsewhere. Raise it when you want several chunks of one file;
    suppressed_same_file counts what the cap dropped, and `files` counts
    distinct paths returned.

    mode/judge/est_seconds are echoed so you can see which stage-2 ran.
    skipped counts files the walk could not read, so coverage gaps are
    visible rather than silent. timings is the binary's own per-stage
    milliseconds, verbatim — use it to tell a cold judge from a big tree;
    est_seconds is the projection, timings.total the measurement.
    """
    + _DETAIL_DOC
    + _READING_HITS
)

_SEARCH_DOC = (
    """Hybrid (BM25 + vector) search over files that have been INDEXED.

    Use when the tree is already indexed and you want the fast incremental
    path. If the root is not indexed this fails with a hint naming
    `index`; if you have not indexed anything yet, prefer `quick`, which
    needs no preparation. k is clamped to 1..=100.

    per_file (default 3, 0 disables) caps hits per file; capped rows are
    backfilled at the tail in rank order, so recall never drops — only
    ordering changes.

    timings is the binary's own per-stage milliseconds (walk, embed/rerank,
    daemon, total), passed through verbatim. It is the measurement;
    est_seconds, where present, is only a projection.

    Every hit carries `stale` and `indexed_mtime`, so a citation is
    checkable without re-indexing: "fresh" (mtime and size match),
    "changed" (the file moved since — line numbers may have shifted),
    "deleted" (nothing at that path), "unknown" (could not stat it). Read
    freshness before quoting a hit as current fact; only "fresh" makes a
    quote a statement about the file today. A stat cannot see content, so
    an in-place rewrite that kept size and mtime still reads "fresh".
    """
    + _DETAIL_DOC
    + _READING_HITS
)


def _fail(label: str, exc: EgrError) -> Exception:
    """Render any client failure as one exception carrying message AND hint.

    The binary's ``{"error":{"message","hint"}}`` arrives as
    :class:`EgrCommandError` with both fields preserved; ``str(exc)`` already
    carries the ``fix:`` line and the stderr tail, so nothing actionable is
    dropped on the way to ``isError``. Usage errors are the caller's mistake
    and stay ``ValueError`` so they read as a bad tool call, not a binary
    fault.
    """
    if isinstance(exc, EgrUsageError):
        return ValueError(f"{label}: {exc.message}")
    if isinstance(exc, (EgrVersionError, EgrCapabilityError)):
        return RuntimeError(f"{label}: {exc.message}")
    if isinstance(exc, EgrBinaryMissingError):
        return RuntimeError(f"{label}: egr binary unavailable: {exc.message}")
    if isinstance(exc, EgrTimeoutError):
        return RuntimeError(f"{label}: {exc.message}")
    return RuntimeError(f"{label}: {exc.message}")


def create(client: EgrClient | None = None) -> FastMCP:
    """Build the FastMCP app with the five egr tools bound to ``client``.

    ``client`` is injectable so tests can point the tools at a temp dir or a
    fake; production startup constructs one :class:`EgrClient` and passes it
    in.
    """
    egr: EgrClient = client if client is not None else EgrClient()

    mcp = FastMCP("egr")

    @mcp.tool(description=_QUICK_DOC)
    def quick(
        query: str,
        path: str,
        k: int = 10,
        detail: Literal["paths", "snippet", "full"] = "snippet",
        judge: Literal["hs1", "embedder"] | None = None,
        per_file: int = 1,
    ) -> dict:
        """Index-free search. Schema prose: ``_QUICK_DOC`` (see its comment)."""
        try:
            return egr.quick(
                query=query, path=path, k=k, detail=detail, judge=judge,
                per_file=per_file,
            )
        except EgrError as exc:
            raise _fail("quick failed", exc) from exc

    @mcp.tool(description=_SEARCH_DOC)
    def search(
        query: str,
        root: str | None = None,
        path: str | None = None,
        k: int = 10,
        detail: Literal["paths", "snippet", "full"] = "snippet",
        per_file: int = 3,
    ) -> dict:
        """Index-backed search. Schema prose: ``_SEARCH_DOC``."""
        try:
            return egr.search(
                query=query, root=root, path=path, k=k, detail=detail,
                per_file=per_file,
            )
        except EgrError as exc:
            raise _fail("search failed", exc) from exc

    # `index` is deliberately NOT a tool (Ray, 2026-11-25). Building an index
    # pins every core for minutes (measured ~8 min per 4 MB), and an agent that
    # calls it mid-conversation looks identical to a hung process. It stays a
    # CLI/operator action: `egr index <path>`. Agents use `quick` (no index) or
    # `search` (against an index that already exists).

    @mcp.tool
    def status(root: str | None = None, fleet: bool = False) -> dict:
        """Check what exists before blaming latency: index state, or daemons.

        fleet=False (default) reports the index for `root`: indexed, model,
        dim, chunks, paths, vectors consistency, and binary_version. Cheap: no
        model load, ~2 ms. Call it to see whether a root is indexed at all
        before `search` or `index`.

        fleet=True lists EVERY daemon in the default socket dirs, each with
        pid, uptime_s, rss_mb, requests_served, socket and the residents table
        (model, kind, model_id, runtime, idle_s). Use it to answer "is a daemon
        warm, and what is holding my RAM" before concluding that a slow call is
        the tool's fault. `count` is how many answered; `not_answering` counts
        socket nodes that exist but did not reply — a wedged daemon is shown,
        not hidden. An empty fleet is a normal answer, not an error.
        """
        try:
            return egr.status(root=root, fleet=fleet)
        except EgrError as exc:
            raise _fail("status failed", exc) from exc

    @mcp.tool
    def drop(path: str | None = None, all: bool = False, root: str | None = None) -> dict:
        """Remove a path, or with all=true the ENTIRE index, from an index.

        Destructive and irreversible. Exactly one of `path` or `all=true` is
        required — passing neither or both is rejected here, independently of
        the binary. Use it to prune vanished files or wipe before a full
        re-index. Returns {"dropped": <chunks removed>, "paths": <paths
        removed>} or {"dropped", "scope": "all"}. `dropped` counts chunks, not
        files.
        """
        try:
            return egr.drop(path=path, all=all, root=root)
        except EgrError as exc:
            raise _fail("drop failed", exc) from exc

    return mcp


IDLE_EXIT_ENV = "EGR_MCP_IDLE_EXIT"


#: Monotonic time of the last tool call, refreshed by the wrapper below.
_LAST_CALL = [time.monotonic()]

_TOOL_METHODS = ("search", "quick", "index", "status", "verify", "drop")


def _touch_tool_calls(client: object) -> None:
    """Refresh the idle clock on every tool call.

    CPU ticks were the first idea and they are wrong for this process: measured
    2026-11-26, an idle server still burned ~36% CPU (10.9 s user over 30 s wall)
    waiting on stdio, so "no CPU" never happened and the watchdog never fired.
    Counting calls at the client boundary is exact instead.
    """
    for name in _TOOL_METHODS:
        fn = getattr(client, name, None)
        if fn is None:
            continue

        def wrapper(*args: object, _fn: object = fn, **kwargs: object) -> object:
            _LAST_CALL[0] = time.monotonic()
            return _fn(*args, **kwargs)  # type: ignore[operator]

        setattr(client, name, wrapper)


def _has_children() -> bool:
    """True while any child process is alive, i.e. a tool call is in flight."""
    for task in Path("/proc/self/task").iterdir():
        children = task / "children"
        try:
            if children.read_text(encoding="utf-8").strip():
                return True
        except OSError:
            continue
    return False


def _idle_watchdog(idle_s: float) -> None:
    """Exit when the host is gone, or when no tool has run for `idle_s`.

    opencode spawns one MCP server per connection and does not reap the previous
    one, so a session's reconnects accumulate as live processes: measured
    2026-11-26, 12 pairs (egr-mcp at 85 MB plus free-search-mcp at 127 MB) in one
    burst, ~2.5 GB. Nothing is left to answer, so exiting cannot break a client
    that still cares.
    """
    parent = os.getppid()
    while True:
        time.sleep(min(15.0, max(1.0, idle_s / 2)))
        if os.getppid() != parent:
            os._exit(0)
        if _has_children():
            _LAST_CALL[0] = time.monotonic()
            continue
        if time.monotonic() - _LAST_CALL[0] >= idle_s:
            os._exit(0)


def main() -> None:
    """Console-script entry point: build the app and run it over stdio."""
    client = EgrClient()
    _touch_tool_calls(client)
    mcp = create(client)
    # Startup log to stderr (stdout belongs to the MCP stdio protocol).
    # Probe once here and freeze the verdict; below the floor or missing a
    # capability we print a one-line ERROR naming the fix but do NOT hard-exit
    # — a startup message never reaches an agent's transcript, so the per-call
    # error raised on the first tool call is what informs it.
    try:
        version = ensure_capabilities_ok()
        print(
            f"{client.describe_startup()} version={version} "
            "(floor OK, capabilities OK)",
            file=sys.stderr,
        )
    except (EgrVersionError, EgrCapabilityError) as exc:
        print(f"egr-mcp ERROR: {exc.message}", file=sys.stderr)
    except EgrError as exc:
        print(f"egr-mcp ERROR: {exc.message}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - startup log is best-effort
        print(f"egr-mcp WARNING: startup probe failed: {exc}", file=sys.stderr)
    raw_idle = os.environ.get(IDLE_EXIT_ENV, "").strip()
    if raw_idle:
        try:
            idle_s = float(raw_idle)
        except ValueError:
            print(
                f"egr-mcp WARNING: {IDLE_EXIT_ENV}={raw_idle!r} is not a number; "
                "idle exit disabled",
                file=sys.stderr,
            )
        else:
            if idle_s > 0:
                # Daemon thread: it must never hold the process open on its own,
                # and os._exit from it skips interpreter teardown on purpose —
                # the stdio transport owns a reader thread that would block join.
                threading.Thread(
                    target=_idle_watchdog, args=(idle_s,), daemon=True
                ).start()
                print(f"egr-mcp: idle exit after {idle_s:g}s", file=sys.stderr)
    mcp.run()


if __name__ == "__main__":
    main()
