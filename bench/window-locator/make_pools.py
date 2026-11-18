#!/usr/bin/env python3
"""Candidate POOLS for the probe stratum — replica of quick's selection, cached.

Two modes, and the difference matters:

  --pools committed   Use `bench/ettin-reranker/results/eval-gate/probe_chunks.json`
                      + `probe_pools.json` verbatim. These are the exact chunk
                      bodies and candidate unions that produced the committed
                      `ranks_f2llm_probe.json`, so Arm A can be gated against it
                      byte-for-byte. THIS IS THE GATE MODE.
  --pools replica     Rebuild chunks + pools from `probe/corpus` with the faithful
                      chunker replica and the potion/FTS replica. Reported as a
                      fidelity check: if the replica pools differ from the
                      committed ones, that difference is named rather than hidden.

Both modes emit `{"chunks": [...], "pools": [...], "queries": [...]}` to stdout's
--out path, so the rest of the probe is independent of how the pools were made.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"
CORPUS = f"{EGR}/probe/corpus"
QUERIES = f"{EGR}/probe/queries.tsv"
POTION = f"{EGR}/models/potion"


def read_queries(path=QUERIES):
    """probe/queries.tsv: stratum, category, query, expected_path.

    Verified schema: 4 tab-separated columns on every row, expected_path may
    hold '|'-separated alternatives. The three historical harness bugs came from
    reading this file as query-first, so the parse asserts its own shape and the
    caller prints the first row before running anything.
    """
    rows = []
    for lineno, line in enumerate(open(path, encoding="utf-8"), 1):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            raise ValueError(f"{path}:{lineno}: expected 4 columns, got {len(parts)}")
        stratum, category, query, targets = parts
        if not query.strip():
            raise ValueError(f"{path}:{lineno}: empty query")
        rows.append(
            {
                "stratum": stratum.strip(),
                "category": category.strip(),
                "query": query,
                "targets": [t for t in targets.split("|") if t.strip()],
            }
        )
    return rows


def committed():
    chunks = json.load(open(f"{GATE}/probe_chunks.json"))
    pools = json.load(open(f"{GATE}/probe_pools.json"))
    queries = read_queries()
    if len(pools) != len(queries):
        raise ValueError(f"pools ({len(pools)}) vs queries ({len(queries)}) mismatch")
    out = []
    for q, p in zip(queries, pools):
        if q["query"] != p["query"]:
            raise ValueError(
                f"query order drifted: tsv={q['query']!r} pool={p['query']!r}"
            )
        out.append(
            {
                "stratum": q["stratum"],
                "category": q["category"],
                "query": q["query"],
                "targets": q["targets"],
                "union": p["union"],
                "static_top": p["static_top"],
                "bm25_top": p["bm25_top"],
                "rel_in_union": [
                    i
                    for i in p["union"]
                    if os.path.basename(chunks[i]["path"]) in q["targets"]
                ],
            }
        )
    return chunks, out


def replica(tokenize="porter unicode61"):
    import numpy as np

    import pipeline
    from egr_chunker import assert_defaults
    from potion_static import PotionStatic

    assert_defaults()
    chunks = pipeline.corpus_chunks(CORPUS)
    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    db = pipeline.build_fts([c["body"] for c in chunks], tokenize)
    queries = read_queries()
    out = []
    for q in queries:
        c = pipeline.candidates(potion, q["query"], [x["body"] for x in chunks], db)
        rel = [
            i
            for i in c["union"]
            if os.path.basename(chunks[i]["path"]) in q["targets"]
        ]
        out.append(
            {
                "stratum": q["stratum"],
                "category": q["category"],
                "query": q["query"],
                "targets": q["targets"],
                "union": c["union"],
                "static_top": [i for i, _ in c["static"]],
                "bm25_top": [i for i, _ in c["lex"]],
                "rel_in_union": rel,
                "plan": c["plan"],
            }
        )
    # numpy values are not JSON-serialisable
    for o in out:
        o["union"] = [int(i) for i in o["union"]]
        o["static_top"] = [int(i) for i in o["static_top"]]
        o["bm25_top"] = [int(i) for i in o["bm25_top"]]
        o["rel_in_union"] = [int(i) for i in o["rel_in_union"]]
    return chunks, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", choices=["committed", "replica"], default="committed")
    ap.add_argument("--tokenize", default="porter unicode61")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    chunks, pools = (
        committed() if a.pools == "committed" else replica(a.tokenize)
    )
    n_in = sum(1 for p in pools if p["rel_in_union"])
    doc = {"mode": a.pools, "chunks": chunks, "pools": pools}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(
        f"pools[{a.pools}{'' if a.pools == 'committed' else '/' + a.tokenize}]: "
        f"{len(pools)} queries, {len(chunks)} chunks, "
        f"expected chunk in union for {n_in}/{len(pools)}",
        file=sys.stderr,
    )
    for i, p in enumerate(pools[:3]):
        print(
            f"  [{i}] {p['stratum']}/{p['category']} {p['query']!r} "
            f"-> targets={p['targets']} union={len(p['union'])} "
            f"rel={p['rel_in_union']}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
