#!/usr/bin/env python
"""Probe stratum at NATIVE bekko context (8192). Same pools, same 110-word
slices, same best_rank definition as run_bigate.py:run_probe — only the tok
ceiling moves. Expected outcome: no change (census says probe slices max 794
tokens), and reporting that is the point: it proves the 2048 ceiling was not
clipping this stratum, which keeps the CoREB result interpretable.

Writes ranks_bekko_probe_native.json.
Usage: probe_native.py [--dry-run]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bigate_native import make_native, rss_mb  # noqa: E402

EGR = "/media/ray/data/maintainance/basic-RE/egr"
GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"
SLICE_WORDS = 110


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    pools = json.load(open(f"{GATE}/probe_pools.json"))
    chunks = json.load(open(f"{GATE}/probe_chunks.json"))
    docs = [" ".join(c["body"].split()[:SLICE_WORDS]) for c in chunks]
    names = [c["path"] for c in chunks]
    print(f"probe: {len(pools)} pools, {len(docs)} slice docs", flush=True)

    m = make_native("bekko")
    print(f"model bekko loaded  MAX_TOK={m.max_tok}  RSS {rss_mb():.1f} MB", flush=True)

    lens = [m.tok_len(d) for d in docs]
    print(f"probe slice token lens: max={max(lens)} >2048={sum(1 for x in lens if x > 2048)}",
          flush=True)

    dv_all = m.embed([m.ceremony_doc(names[i], docs[i]) for i in range(len(docs))], label="probe")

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
            json.dump(out, open(f"{HERE}/ranks_bekko_probe_native.json", "w"))

    json.dump(out, open(f"{HERE}/ranks_bekko_probe_native.json", "w"))
    if a.dry_run:
        print(json.dumps(out[0], indent=1))
        return
    print(f"bekko/probe native: {len(out)} queries  peak RSS {rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
