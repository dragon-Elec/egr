"""FastMCP stdio server exposing the ``egr`` hybrid-search CLI as four tools.

Run directly (``python -m egr_mcp.server``) or via the ``egr-mcp`` console
script; both speak MCP over stdio.

Structure: a frozen :class:`EgrClient` is created once at startup (resolved
binary + server-cwd default root) and closed over by the tools — no other
global mutable state. Every tool returns a dict (FastMCP serialises it) and
raises ``ValueError``/``RuntimeError`` for user-facing failures, which
FastMCP converts into ``isError`` tool results. Errors deliberately include
the command line and the stderr tail so an agent can act on them.
"""

from __future__ import annotations

import sys
from typing import Any, Literal

from fastmcp import FastMCP

from .client import (
    EgrBinaryMissingError,
    EgrClient,
    EgrCommandError,
    EgrError,
    EgrJsonError,
    EgrTimeoutError,
    EgrUsageError,
    EgrVersionError,
    ensure_version_ok,
    index_timeout_from_env,
)


def _to_error(prefix: str, exc: EgrError) -> ValueError:
    """Adapt a client exception into a user-facing ValueError."""
    return ValueError(f"{prefix}: {exc.message}")


def _version_gate() -> None:
    """Raise :class:`EgrVersionError` if the resolved binary is too old.

    Uses the module's one-per-binary probe (:func:`ensure_version_ok`);
    raising here per call is what actually informs the agent — a startup
    message never reaches its transcript.
    """
    ensure_version_ok()


def create(client: EgrClient | None = None) -> FastMCP:
    """Build the FastMCP app with the four egr tools bound to ``client``.

    ``client`` is injectable so tests can point the tools at a temp dir or a
    fake; production startup constructs one :class:`EgrClient` and passes it
    in, keeping the module free of other global mutable state.
    """
    egr: EgrClient = client if client is not None else EgrClient()

    mcp = FastMCP("egr")

    @mcp.tool
    def search(
        query: str,
        root: str | None = None,
        path: str | None = None,
        k: int = 10,
        detail: Literal["paths", "snippet", "full"] = "snippet",
        per_file: int = 3,
    ) -> dict:
        """Hybrid (BM25 + embedding) semantic search over indexed local files.

        Use when you need to find code or docs by meaning rather than exact
        string match. Requires the target root to be indexed first — run the
        `index` tool if search reports an empty/missing index. k is clamped
        to 1..=100.

        detail levels (measured cost at k=10):
        - "snippet" (default, ~2 KB): each hit plus a ~160-char match line —
          the one call to judge a hit before reading more.
        - "paths" (~1 KB): rank/line-range/leg evidence only, no match text
          and no body — the cheap list for mapping a topic across files.
        - "full" (~19 KB): the whole chunk body per hit (capped at 2000
          chars with a "truncated" flag) — only when a hit is already judged
          worth reading in full.

        Returned per hit: rank, path, line, line_end, stale, indexed_mtime,
        legs, cosine, bm25; plus "match" (snippet/full) and
        "body"+"truncated" (full).
        Top level: query, k, files, suppressed_same_file, results.

        stale says whether the cited file still looks the way it looked when
        it was indexed: "fresh" (mtime and size match), "changed" (the file
        moved since — the line numbers may have shifted), "deleted" (nothing
        at that path), or "unknown" (could not stat it). indexed_mtime is
        when the index saw the file, in unix seconds, and is present even when
        the file is gone. Read freshness before quoting a hit as current fact;
        only "fresh" makes a quote a statement about the file today. A stat
        cannot see content, so an in-place rewrite that kept size and mtime
        still reads "fresh".

        line..line_end is the CHUNK's span in the file (a chunk can be up to
        ~120 lines; line alone is the chunk start and can sit far from the
        matching text). match.line is the line the SNIPPET itself is centred
        on — use it as the locator. When match.synthetic is true the match
        text is a generated preview for a vector-only hit, NOT a literal
        term occurrence in the file: do not treat match.line as a locator
        then.

        match.locator is the strength of that line's claim, in three states
        (additive in 0.9.0; match.synthetic is derived from it, so they always
        agree). "term": the lexical leg itself found this chunk, so the token
        is part of why it ranked. "occurrence": a rerank/static-scored hit
        where a query token genuinely occurs in the chunk body at a nameable
        line — the token is NOT why it ranked (the judge scored meaning), so
        treat it as a hint, not an answer; inside a long chunk the token can
        sit in an unrelated corner. "preview": no query token occurs at all
        (a paraphrase) and match.line is just the chunk start. If a line must
        be the answer, require locator == "term".

        match.quote is the COMPLETE source line match.line refers to, copied
        verbatim (capped at 200 chars; match.quote_truncated says when). This
        is the field to quote back at a user without reading the file —
        match.text is a rendering (re-centred window, newlines flattened to
        spaces, ellipses added) and is not the file's characters. quote is
        null when there is no honest line to point at, which is the
        synthetic-preview case: there match.line is the chunk start while
        text came from the first non-blank line further down.

        Judging a hit: legs shows which retrieval leg (vector / lexical)
        found it and at what rank within that leg (null = leg missed it).
        cosine is bounded 0..1 and comparable across hits — the one number
        worth judging on when non-null. bm25 is corpus-relative: compare
        hits within one query, never across queries. There is deliberately
        no fused confidence score; judge a hit on legs plus cosine/bm25.
        """
        try:
            return egr.search(
                query=query, root=root, path=path, k=k, detail=detail,
                per_file=per_file,
            )
        except EgrVersionError as exc:
            raise RuntimeError(f"egr version unsupported: {exc.message}") from exc
        except EgrUsageError as exc:
            raise _to_error("invalid search arguments", exc) from exc
        except EgrTimeoutError as exc:
            raise _to_error("search timed out", exc) from exc
        except EgrBinaryMissingError as exc:
            raise RuntimeError(f"egr binary unavailable: {exc.message}") from exc
        except (EgrCommandError, EgrJsonError) as exc:
            raise _to_error("egr search failed", exc) from exc

    @mcp.tool
    def index(
        path: str,
        root: str | None = None,
        force: bool = False,
        no_ignore: bool = False,
    ) -> dict:
        """Index a file or folder for hybrid semantic search (incremental by
        size+mtime+content-hash; safe to re-run — it resumes). Use before
        searching a directory for the first time, or after bulk edits.

        Cost: ~8 minutes per 4 MB of source, so budget accordingly. The
        timeout defaults to 1800 s and is configurable via the
        EGR_MCP_INDEX_TIMEOUT env var (seconds). index is NEVER retried
        automatically — a timed-out run is killed and leaves partial state;
        the same command resumes incrementally, so re-run it to complete.

        If root is omitted, the index is written under <path>/egr (egr >=
        0.2.0 behaviour), so pass the same root to search afterwards.
        force=True rebuilds from scratch (needed after a model swap);
        no_ignore=True bypasses .gitignore/.ignore rules. Returns the
        summary dict: files_seen, files_updated, files_unchanged, chunks,
        seconds, model, pruned.
        """
        try:
            return egr.index(path=path, root=root, force=force, no_ignore=no_ignore)
        except EgrVersionError as exc:
            raise RuntimeError(f"egr version unsupported: {exc.message}") from exc
        except EgrUsageError as exc:
            raise _to_error("invalid index arguments", exc) from exc
        except EgrTimeoutError as exc:
            raise _to_error(
                "index timed out — the index may be in a partial state; "
                "the same command resumes incrementally, re-run it to "
                "complete",
                exc,
            ) from exc
        except EgrBinaryMissingError as exc:
            raise RuntimeError(f"egr binary unavailable: {exc.message}") from exc
        except (EgrCommandError, EgrJsonError) as exc:
            raise _to_error("egr index failed", exc) from exc

    @mcp.tool
    def status(root: str | None = None) -> dict:
        """Report index status for a root: indexed flag, model, dimension,
        chunk and path counts, vector consistency, plus the egr binary
        version (as "binary_version").

        Cheap: no model load, ~2 ms — safe to call first to check whether a
        root is indexed at all before running search or index. The default
        root is this server's startup working directory and is reported in
        the "root" field.
        """
        try:
            return egr.status(root=root)
        except EgrVersionError as exc:
            raise RuntimeError(f"egr version unsupported: {exc.message}") from exc
        except EgrTimeoutError as exc:
            raise _to_error("status timed out", exc) from exc
        except EgrBinaryMissingError as exc:
            raise RuntimeError(f"egr binary unavailable: {exc.message}") from exc
        except (EgrCommandError, EgrJsonError) as exc:
            raise _to_error("egr status failed", exc) from exc

    @mcp.tool
    def drop(path: str | None = None, all: bool = False, root: str | None = None) -> dict:
        """Remove a path (or, with all=true, the ENTIRE index) from an index.
        Destructive and irreversible: all=true must be passed explicitly and
        is never inferred; exactly one of path or all=true is required. Use
        to prune vanished files or wipe before a full re-index. Returns
        {"dropped": <chunks removed>, "paths": <paths removed>} or
        {"dropped", "scope": "all"}.
        """
        if not path and not all:
            raise ValueError(
                "drop requires exactly one of 'path' or 'all=true'; pass "
                "'all=true' explicitly to wipe the entire index"
            )
        if path and all:
            raise ValueError(
                "drop received both 'path' and 'all=true'; pass exactly one "
                "(all=true is destructive and must be explicit and unambiguous)"
            )
        try:
            return egr.drop(path=path, all=all, root=root)
        except EgrVersionError as exc:
            raise RuntimeError(f"egr version unsupported: {exc.message}") from exc
        except EgrUsageError as exc:
            raise _to_error("invalid drop arguments", exc) from exc
        except EgrTimeoutError as exc:
            raise _to_error("drop timed out", exc) from exc
        except EgrBinaryMissingError as exc:
            raise RuntimeError(f"egr binary unavailable: {exc.message}") from exc
        except (EgrCommandError, EgrJsonError) as exc:
            raise _to_error("egr drop failed", exc) from exc

    return mcp


def main() -> None:
    """Console-script entry point: build the app and run it over stdio."""
    client = EgrClient()
    mcp = create(client)
    # Startup log to stderr (stdout belongs to the MCP stdio protocol).
    # Probe egr --version ONCE here and freeze the verdict (ensure_version_ok
    # caches it per binary path); below the floor it prints a one-line ERROR
    # naming both versions and the fix — but does NOT hard-exit: a startup
    # message never reaches an agent's transcript, so the per-call
    # EgrVersionError raised on the first tool call is what informs it.
    try:
        version_probed = ensure_version_ok()
        print(
            f"egr-mcp: {client.describe_startup()} "
            f"binary={version_probed} (floor OK)",
            file=sys.stderr,
        )
    except EgrVersionError:
        # ensure_version_ok already printed the one-line ERROR to stderr.
        pass
    except Exception as exc:  # noqa: BLE001 - startup log is best-effort
        print(f"egr-mcp WARNING: startup probe failed: {exc}", file=sys.stderr)
    mcp.run()


if __name__ == "__main__":
    main()
