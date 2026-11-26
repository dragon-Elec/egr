#!/usr/bin/env python3
"""Probe corpus with hs-embed-1 alone: chunk -> embed -> cosine -> found@10 / top1.

The instrument, stated so it is not confused with the banked probe number:
  THIS is an embedder alone. Chunks come from pyegr.chunker (the Python port of
  egr's line-window chunker, byte-parity tested), one chunk = one searchable unit,
  ranking is a raw cosine dot product on normalised vectors, and a document is
  "found" when any chunk of its file lands in the doc-ranked top-10.
  The banked 46/49 found and 36/49 top-1 for f2llm come from `egr quick`, which is
  a PIPELINE: a BM25 leg, a static potion stage-1 gate, a union cap, an hs1
  cross-encoder rerank. Those are not the same instrument and must not be
  compared as if they were.

Usage: python3 probe_eval.py --model hs [--dim 384] [--k 10]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
from hsembed_lib import HsEmbed, rss_mb  # noqa: E402
from pyegr.chunker import chunk  # noqa: E402

CORPUS = os.path.join(REPO, "probe/corpus")
QUERIES = os.path.join(REPO, "probe/queries.tsv")


def load_queries() -> list[dict]:
    rows = []
    for line in open(QUERIES):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        stratum, category, q, expected = line.split("\t")
        rows.append({"stratum": stratum, "category": category, "query": q,
                     "expected": expected.split("|")})
    return rows


def corpus_files() -> list[tuple[str, str]]:
    """(relpath, text) for every regular file under probe/corpus."""
    out = []
    for root, dirs, files in os.walk(CORPUS):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, CORPUS)
            try:
                out.append((rel, open(p, encoding="utf-8").read()))
            except UnicodeDecodeError:
                print(f"skip non-utf8 {rel}", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hs", choices=["hs"])
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    qs = load_queries()
    print(f"{len(qs)} queries from {os.path.relpath(QUERIES, REPO)}", flush=True)
    print("first:", repr(qs[0]["query"]), "->", qs[0]["expected"], flush=True)

    files = corpus_files()
    units: list[tuple[str, int, str]] = []  # (file relpath, chunk idx, text)
    for rel, text in files:
        for i, c in enumerate(chunk(text)):
            units.append((rel, i, c.text))
    print(f"{len(files)} files -> {len(units)} chunks", flush=True)

    m = HsEmbed(max_tok=2048)
    print(f"model loaded, peak RSS {rss_mb():.0f} MB", flush=True)
    vecs = m.embed([u[2] for u in units], dim=a.dim if a.dim < 384 else None)
    qvecs = m.embed([q["query"] for q in qs], dim=a.dim if a.dim < 384 else None)
    print(f"embedded {len(vecs)} chunks + {len(qvecs)} queries, "
          f"peak RSS {rss_mb():.0f} MB", flush=True)

    scores = qvecs @ vecs.T
    recs = []
    for i, q in enumerate(qs):
        order = np.argsort(-scores[i])
        docs: list[str] = []
        seen: set[str] = set()
        for j in order:
            f = units[j][0]
            if f in seen:
                continue
            seen.add(f)
            docs.append(f)
            if len(docs) >= a.k:
                break
        want = {os.path.basename(e) for e in q["expected"]}
        rank = next((r + 1 for r, d in enumerate(docs) if os.path.basename(d) in want), None)
        recs.append({"query": q["query"], "stratum": q["stratum"], "expected": q["expected"],
                     "top1": docs[:1], "top10": docs, "rank": rank,
                     "found10": rank is not None})

    n = len(recs)
    found = sum(r["found10"] for r in recs)
    top1 = sum(r["rank"] == 1 for r in recs)
    print(f"\nfound@10 {found}/{n}   top1 {top1}/{n}", flush=True)
    by: dict[str, list[int]] = {}
    for r in recs:
        acc = by.setdefault(r["stratum"], [0, 0, 0])
        acc[0] += 1
        acc[1] += r["found10"]
        acc[2] += r["rank"] == 1
    for s, (nn, f, t) in sorted(by.items()):
        print(f"  {s:10s} n={nn:2d}  found@10 {f:2d}/{nn}  top1 {t:2d}/{nn}", flush=True)
    print("\nmisses:", flush=True)
    for r in recs:
        if not r["found10"]:
            print(f"  [{r['stratum']}] {r['query'][:50]!r} want {r['expected']} got {r['top10'][:3]}",
                  flush=True)

    if a.out:
        json.dump({"summary": {"model": "hs-embed-1", "dim": a.dim, "n": n,
                              "found10": found, "top1": top1,
                              "by_stratum": {s: {"n": v[0], "found10": v[1], "top1": v[2]}
                                             for s, v in by.items()}},
                  "records": recs}, open(os.path.join(HERE, a.out), "w"), indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
