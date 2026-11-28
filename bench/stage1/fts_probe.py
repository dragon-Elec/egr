#!/usr/bin/env python3
"""Does EGR_CONTEXT=path make path tokens searchable, without making words noisy?

Builds the same transient FTS5 table `quick` builds, once off and once with the
path line, over `probe/corpus`, then reports for three MATCH expressions:

* `lib`      -- a DIRECTORY component, present in many paths
* `retry`    -- a FILE STEM, present in one path
* `maxUnavailable` -- a CONTENT token that appears in bodies, not paths

The check is (a) path-only tokens start hitting when context is on, and (b) a
content token's top-5 does not reorder, because a path line adds `rs`/`lib` to
every row and shifts IDF. Their BM25 is FTS5's own, so both sides are the same
scoring function.

    python3 bench/stage1/fts_probe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from pyegr import quick_run  # noqa: E402
from pyegr.quick import context_text  # noqa: E402
from pyegr.search import fts_query, lexical_hits  # noqa: E402

CORPUS = ROOT / "probe" / "corpus"
QUERIES = ("lib", "retry", "maxUnavailable")


def table(mode: str):
    opts = quick_run.RunOptions(
        query="q", target=CORPUS, k=10, detail="paths", per_file=1, fast=True,
        slice_words=110, static_depth=None, bm25_quota=None, union_cap=None,
        judge="hs1", judge_explicit=False, locator="off", no_ignore=False,
        budget_seconds=10.0, max_bytes=100 * 1024 * 1024, embedder=None, quiet=True,
    )
    chunks, _ = quick_run._retain(CORPUS, opts)
    texts = [context_text(c.body, c.path, str(CORPUS), mode) for c in chunks]
    return chunks, quick_run._build_fts(chunks, texts)


def top(conn, chunks, expr: str, n: int = 5) -> tuple[int, list[tuple[str, int, float]]]:
    total = conn.execute(
        "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (fts_query(expr),)
    ).fetchone()[0]
    out = []
    for cid, bm25 in lexical_hits(conn, fts_query(expr), 50):
        c = chunks[cid - 1]
        out.append((c.path.rsplit("probe/corpus/", 1)[-1], c.line, round(bm25, 3)))
        if len(out) == n:
            break
    return total, out


def main() -> int:
    for mode in ("off", "path"):
        chunks, conn = table(mode)
        print(f"\n== EGR_CONTEXT={mode} ({len(chunks)} chunks)")
        for expr in QUERIES:
            total, hits = top(conn, chunks, expr)
            print(f"  {expr!r:18s} rows={total:2d} top5={hits}")
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
