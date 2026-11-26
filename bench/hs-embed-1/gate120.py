#!/usr/bin/env python3
"""The 120-query routing gate, embedder-alone, on the banked 900-doc tree.

Reuses, without re-typing either rule:
  bench/coreb/quick_parity.py::load_coreb  the banked sampling: first 120 queries
      with language_constraint == "none" whose qrels hit a doc, plus the 900-doc
      tree (answer docs, then parquet-order top-up to 3 x 300).
  bench/coreb/quick_parity.py::score       found@10 / top1 against the rel=2 set,
      doc-level, rank = best rank of that doc.

Instrument: embedder alone — one cosine pass over the 900 docs. The banked
112/120 found@10 and 66/120 top-1 are `egr quick`, which adds BM25, the static
potion stage-1 gate with a depth-40 union, and an hs1 cross-encoder rerank. Same
corpus, same queries, same scorer; not the same instrument.

Usage: python3 gate120.py --vecs results/hs-embed-1-vecs.npz [--dim 384] --out results/gate120-dim384.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "bench/coreb"))
import quick_parity as qp  # noqa: E402
from hsembed_lib import l2  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vecs", default="results/hs-embed-1-vecs.npz")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    picked, rel, docs, needed = qp.load_coreb(limit=120, n_docs_floor=300)
    print(f"{len(picked)} queries, {len(needed)} docs in the banked tree", flush=True)

    z = np.load(os.path.join(HERE, a.vecs))
    doc_ids = list(z["doc_ids"])
    q_ids = list(z["query_ids"])
    pos = {d: i for i, d in enumerate(doc_ids)}
    sub = [pos[d] for d in sorted(needed) if d in pos]
    assert len(sub) == len(needed), f"{len(needed) - len(sub)} tree docs missing a vector"
    sub_ids = [doc_ids[i] for i in sub]
    dv = l2(np.asarray(z["docs"])[sub][:, : a.dim])
    qpos = {q: i for i, q in enumerate(q_ids)}
    qv = l2(np.asarray(z["queries"])[[qpos[q["query_id"]] for q in picked]][:, : a.dim])
    print(f"doc matrix {dv.shape}, query matrix {qv.shape}", flush=True)

    scores = qv @ dv.T
    rows = []
    for i, q in enumerate(picked):
        order = np.argsort(-scores[i])[: a.k]
        ranked = [sub_ids[j] for j in order]
        rel2 = {d for d, r in rel.get(q["query_id"], {}).items() if r == 2}
        s = qp.score({"results": [{"path": d} for d in ranked]}, rel2, a.k)
        rows.append({"query_id": q["query_id"], "found10": s["found10"], "top1": s["top1"],
                     "rank": s["rank"], "rel2": sorted(rel2), "top10": ranked})

    n = len(rows)
    found = sum(r["found10"] for r in rows)
    top1 = sum(r["top1"] for r in rows)
    print(f"\nfound@10 {found}/{n}   top1 {top1}/{n}   (banked quick: 112/120, 66/120)", flush=True)
    for r in rows:
        if not r["found10"]:
            print(f"  miss {r['query_id']} want {r['rel2'][:2]} got {r['top10'][:3]}", flush=True)
    json.dump({"summary": {"model": "hs-embed-1", "dim": a.dim, "n": n,
                           "found10": found, "top1": top1, "tree_docs": len(sub_ids)},
               "queries": rows}, open(os.path.join(HERE, a.out), "w"), indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
