#!/usr/bin/env python3
"""Quantify the FTS5 IDF shift a path line causes: does it scale with LENGTH or COUNT?

`EGR_CONTEXT=path` prepends the relative path to every FTS5 row. Paths are made
of words (`lib`, `rs`, `src`, `python`), so the same content token now sits in a
table where those words are common. FTS5's bm25 is a normalised score, so a
content token's score moves even though the token's own postings did not.

Two axes, measured separately on `probe/corpus` (the same chunks `quick` builds):

* PREFIX LENGTH, at fixed row count: 0 (off), 1, 2, 4 synthetic path components.
  If bm25 moves as components are added, the mechanism is average row length.
* ROW COUNT, at fixed prefix: the same chunks duplicated 2x and 4x, with and
  without the path line. If the shift grows with N, the mechanism is the
  document-frequency term.

The content tokens are chosen because they occur in bodies and never in a path
(`maxUnavailable`, `localStorage`, `workstation`, `backoff`); a token that also
appears in a path is measuring the other effect.

    python3 bench/stage1/idf_shift.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from pyegr import quick_run  # noqa: E402
from pyegr.context_text import context_text  # noqa: E402
from pyegr.quick import QuickChunk  # noqa: E402
from pyegr.search import fts_query, lexical_hits  # noqa: E402

CORPUS = ROOT / "probe" / "corpus"
CONTENT = ("maxUnavailable", "localStorage", "workstation", "backoff")
#: Path components added above the basename. `src`/`lib` are the words whose IDF
#: the real prefix actually disturbs.
COMPONENTS = ("src", "lib", "mod", "test")


def chunks() -> list[QuickChunk]:
    opts = quick_run.RunOptions(
        query="q", target=CORPUS, k=10, detail="paths", per_file=1, fast=True,
        slice_words=110, static_depth=None, bm25_quota=None, union_cap=None,
        judge="hs1", judge_explicit=False, locator="off", no_ignore=False,
        budget_seconds=10.0, max_bytes=100 * 1024 * 1024, embedder=None, quiet=True,
    )
    got, _ = quick_run._retain(CORPUS, opts)
    return list(got)


def fake_path(chunk: QuickChunk, depth: int) -> str:
    """`/r/<depth components>/<real basename>` -- fixed path COUNT, growing LENGTH."""
    name = Path(chunk.path).name
    comps = [COMPONENTS[i % len(COMPONENTS)] for i in range(depth)]
    return "/".join(("/r", *comps, name))


def table(rows: list[QuickChunk], depth: int) -> tuple[sqlite3.Connection, list[str]]:
    texts = [
        context_text(
            c.body,
            fake_path(c, depth),
            "/r",
            "path" if depth else "off",
        )
        for c in rows
    ]
    return quick_run._build_fts(rows, texts), texts


def stats(conn: sqlite3.Connection, texts: list[str]) -> tuple[int, float]:
    n = conn.execute("SELECT count(*) FROM chunks_fts").fetchone()[0]
    mean_words = sum(len(t.split()) for t in texts) / max(1, len(texts))
    return n, round(mean_words, 1)


def probe_token(conn: sqlite3.Connection, token: str) -> tuple[int, float | None, int | None]:
    rows = conn.execute(
        "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (fts_query(token),)
    ).fetchone()[0]
    hits = lexical_hits(conn, fts_query(token), 1)
    if not hits:
        return rows, None, None
    return rows, round(hits[0][1], 4), hits[0][0]


def report(label: str, rows: list[QuickChunk], depth: int, base: dict[str, float | None]) -> None:
    conn, texts = table(rows, depth)
    n, mean_words = stats(conn, texts)
    print(f"\n== {label}: rows={n} mean_words/row={mean_words}")
    for token in CONTENT:
        hits, bm25, top = probe_token(conn, token)
        delta = ""
        old = base.get(token)
        if bm25 is not None and old:
            delta = f" delta={100.0 * (bm25 - old) / old:+.2f}%"
        print(f"  {token:16s} rows={hits:2d} top_bm25={bm25}{delta} (chunk {top})")
    conn.close()


def main() -> int:
    rows = chunks()
    base: dict[str, float | None] = {}
    conn, texts = table(rows, 0)
    print(f"== off: rows={stats(conn, texts)[0]} mean_words/row={stats(conn, texts)[1]}")
    for token in CONTENT:
        hits, bm25, top = probe_token(conn, token)
        base[token] = bm25
        print(f"  {token:16s} rows={hits:2d} top_bm25={bm25} (chunk {top})")
    conn.close()

    print("\n# PREFIX LENGTH at fixed row count")
    for depth in (1, 2, 4):
        report(f"path depth={depth}", rows, depth, base)

    print("\n# ROW COUNT at fixed prefix (depth=2)")
    for mult, label in ((2, "2x rows"), (4, "4x rows")):
        report(f"off, {label}", rows * mult, 0, base)
        report(f"path depth=2, {label}", rows * mult, 2, base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
