#!/usr/bin/env python
"""Re-rank the PROBE stratum from the COMMITTED probe_pools.json / probe_chunks.json
(no potion re-embed — the pools are the frozen artifact). ONE model per process.

Identical ranking rule to probe_stratum.py: candidate texts are 110-word slices
of the committed chunk bodies; the answer is the best rank of any expected-file
chunk inside the union.

Output: <out> (ranks_<model>_probe_fixed.json shape).

Usage: probe_rerank.py --model e17 --out <path>
"""
import argparse, json, os, sys
import numpy as np

PROBE = "/tmp/opencode/ettin-probe"
EGR = "/media/ray/data/maintainance/basic-RE/egr"
RESULTS = f"{EGR}/bench/ettin-reranker/results/eval-gate"
SLICE_WORDS = 110  # quick's rerank unit (mod.rs SLICE_WORDS)

sys.path.insert(0, f"{EGR}/bench/ettin-reranker")
from rerank_run import Ettin, F2llm


def slice_words(body, n=SLICE_WORDS):
    return " ".join(body.split()[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["f2llm", "e17", "e32"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    pools = json.load(open(f"{RESULTS}/probe_pools.json"))
    chunks = json.load(open(f"{RESULTS}/probe_chunks.json"))

    m = F2llm() if a.model == "f2llm" else Ettin("m17" if a.model == "e17" else "m32")

    out = []
    for p in pools:
        union = p["union"]
        texts = [slice_words(chunks[i]["body"]) for i in union]
        names = [os.path.basename(chunks[i]["path"]) for i in union]
        if a.model == "f2llm":
            scores = m.score(p["query"], texts, names)
        else:
            scores = m.score(p["query"], texts)
        order = np.argsort(-scores)
        relset = set(p["rel_in_union"])
        best_rank = None
        for rank_pos, i in enumerate(order, 1):
            if union[i] in relset:
                best_rank = rank_pos
                break
        out.append({"query": p["query"], "targets": p["targets"],
                    "best_rank": best_rank, "n_union": len(union),
                    "n_rel": len(p["rel_in_union"])})
    with open(a.out, "w") as f:
        json.dump(out, f)
    hit1 = sum(1 for o in out if o["best_rank"] == 1)
    hit3 = sum(1 for o in out if o["best_rank"] and o["best_rank"] <= 3)
    print(f"{a.model} probe(fixed): top1 {hit1}/{len(out)}, top3 {hit3}/{len(out)} -> {a.out}")


if __name__ == "__main__":
    main()
