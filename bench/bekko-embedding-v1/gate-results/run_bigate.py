#!/usr/bin/env python
"""Stratum A/B runner: a bi-encoder (bekko or f2llm) over Pool-A eval pools.

Bi-encoder shape (NOT the cross-encoder pair loop of run_hsrank.py):
  embed the query ONCE, embed each candidate ONCE, rank by cosine.
  For a whole stratum we embed the union of used subset slots once and reuse
  them across queries (the index shape), then each query is one dot-product.

Datasets:
  cosqa : bench/data/pools_cosqa.json + subset_cosqa.json (the committed gate
          pools; f2llm's reference ranks live in eval-gate/ranks_f2llm_cosqa.json)
  soqa  : gate-results/pools_soqa.json + subset_soqa.json (built by
          build_soqa_pools.py, same Pool-A recipe as evalgate.py)
  probe : eval-gate/probe_pools.json + probe_chunks.json (110-word slices)

Metric definitions are identical to metrics_fixed.py / metrics_hs1.py, so the
numbers are directly comparable to the committed hs1/f2llm rows.

Usage: run_bigate.py --model bekko|f2llm --dataset cosqa|soqa|probe
Writes gate-results/ranks_<model>_<dataset>.json (incrementally every 50).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bigate_lib import EGR, make, rss_mb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"
DATA = f"{EGR}/bench/data"
SLICE_WORDS = 110  # run_hsrank.py's probe slice


def load_stratum(ds):
    if ds == "cosqa":
        pools = json.load(open(f"{DATA}/pools_cosqa.json"))
        subset = json.load(open(f"{DATA}/subset_cosqa.json"))
        docs = [r["text"] for r in subset]
        names = [r["_id"] for r in subset]
    elif ds == "soqa":
        pools = json.load(open(f"{HERE}/pools_soqa.json"))
        subset = json.load(open(f"{HERE}/subset_soqa.json"))
        docs = [r["text"] for r in subset]
        names = [r["_id"] for r in subset]
    elif ds == "probe":
        pools = json.load(open(f"{GATE}/probe_pools.json"))
        chunks = json.load(open(f"{GATE}/probe_chunks.json"))
        docs = [" ".join(c["body"].split()[:SLICE_WORDS]) for c in chunks]
        names = [c["path"] for c in chunks]
    else:
        raise SystemExit(f"unknown dataset {ds}")
    return pools, docs, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bekko", "f2llm"])
    ap.add_argument("--dataset", required=True, choices=["cosqa", "soqa", "probe"])
    ap.add_argument("--dry-run", action="store_true", help="one query, print the record, exit")
    a = ap.parse_args()

    pools, docs, names = load_stratum(a.dataset)
    print(f"{a.dataset}: {len(pools)} pools, {len(docs)} subset docs", flush=True)

    m = make(a.model)
    print(f"model {a.model} loaded  RSS {rss_mb():.1f} MB", flush=True)

    if a.dataset == "probe":
        return run_probe(m, a, pools, docs, names)

    # union of subset slots actually used by any pool_a across the stratum
    used = sorted({s for p in pools for s in p["pool_a"]})
    t0 = time.time()
    doc_vecs = m.embed([m.ceremony_doc(names[s], docs[s]) for s in used])
    emb_s = time.time() - t0
    pos = {s: i for i, s in enumerate(used)}
    print(f"embedded {len(used)} docs in {emb_s:.1f}s  RSS {rss_mb():.1f} MB", flush=True)

    # dry-run: one query, eyeball the record before the loop (AGENTS.md)
    if a.dry_run:
        p = pools[0]
        qv = m.embed([m.ceremony_query(p["query"])])[0]
        sc = doc_vecs[[pos[s] for s in p["pool_a"]]] @ qv
        order = np.argsort(-sc)
        rank = int(np.where(order == p["pool_a"].index(p["rel_slot"]))[0][0]) + 1
        print(json.dumps({"query": p["query"][:60], "rel_slot": p["rel_slot"],
                          "n_pool_a": len(p["pool_a"]), "rank": rank,
                          "top3_slots": [p["pool_a"][i] for i in order[:3]]}), flush=True)
        return

    out = []
    qt = []
    for i, p in enumerate(pools):
        t1 = time.time()
        qv = m.embed([m.ceremony_query(p["query"])])[0]
        sc = doc_vecs[[pos[s] for s in p["pool_a"]]] @ qv
        qt.append(time.time() - t1)
        order = np.argsort(-sc)
        rank = int(np.where(order == p["pool_a"].index(p["rel_slot"]))[0][0]) + 1
        out.append({"query": p["query"], "rel_slot": p["rel_slot"], "pool_a": {"rank": rank}})
        if (i + 1) % 50 == 0:
            json.dump(out, open(f"{HERE}/ranks_{a.model}_{a.dataset}.json", "w"))
            print(f"  [{i+1}/{len(pools)}] last rank {rank}  {sum(qt)/len(qt)*1000:.0f} ms/query",
                  flush=True)
    json.dump(out, open(f"{HERE}/ranks_{a.model}_{a.dataset}.json", "w"))
    print(f"{a.model}/{a.dataset}: {len(out)} queries  embed {emb_s:.1f}s  "
          f"per-query {sum(qt)/len(qt)*1000:.0f} ms  peak RSS {rss_mb():.1f} MB", flush=True)


def run_probe(m, a, pools, docs, names):
    from bigate_lib import rss_mb as _rss
    # embed every chunk ONCE (bi-encoder property); reuse across queries
    dv_all = m.embed([m.ceremony_doc(names[i], docs[i]) for i in range(len(docs))])
    out = []
    for i, p in enumerate(pools):
        union = p["union"]
        qv = m.embed([m.ceremony_query(p["query"])])[0]
        sc = dv_all[union] @ qv
        order = np.argsort(-sc)
        relset = set(p["rel_in_union"])
        best = None
        for rank_pos, idx in enumerate(order, 1):
            if union[idx] in relset:
                best = rank_pos
                break
        out.append({"query": p["query"], "targets": p["targets"], "best_rank": best,
                    "n_union": len(union), "n_rel": len(p["rel_in_union"])})
        if (i + 1) % 10 == 0:
            json.dump(out, open(f"{HERE}/ranks_{a.model}_probe.json", "w"))
    json.dump(out, open(f"{HERE}/ranks_{a.model}_probe.json", "w"))
    print(f"{a.model}/probe: {len(out)} queries  peak RSS {_rss():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
