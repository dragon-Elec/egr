#!/usr/bin/env python
"""Harness validation: run the probe-stratum rerank with the PRE-FIX head
(git 8daab91^) and check it reproduces the committed old probe ranks exactly
(32/48 top1, 37/48 top3, from REPORT.md). If it does, the new probe output is
attributable to the head fix, not the harness.

Usage: validate_probe_oldhead.py <out.json>
"""
import json, os, sys
import numpy as np

EGR = "/media/ray/data/maintainance/basic-RE/egr"
RESULTS = f"{EGR}/bench/ettin-reranker/results/eval-gate"
sys.path.insert(0, f"{EGR}/bench/ettin-reranker")
sys.path.insert(0, "/tmp/opencode/ettin-probe")

# old module is named rerank_old.py but uses PROBE path; import its Ettin
import importlib.util
spec = importlib.util.spec_from_file_location("rerank_old", "/tmp/opencode/ettin-probe/rerank_old.py")
rerank_old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rerank_old)


def slice_words(body, n=110):
    return " ".join(body.split()[:n])


def main():
    out_path = sys.argv[1]
    pools = json.load(open(f"{RESULTS}/probe_pools.json"))
    chunks = json.load(open(f"{RESULTS}/probe_chunks.json"))
    m = rerank_old.Ettin("m17")
    out = []
    for p in pools:
        union = p["union"]
        texts = [slice_words(chunks[i]["body"]) for i in union]
        scores = m.score(p["query"], texts)
        order = np.argsort(-scores)
        relset = set(p["rel_in_union"])
        best = None
        for r, i in enumerate(order, 1):
            if union[i] in relset:
                best = r
                break
        out.append({"query": p["query"], "targets": p["targets"], "best_rank": best,
                    "n_union": len(union), "n_rel": len(p["rel_in_union"])})
    json.dump(out, open(out_path, "w"))
    hit1 = sum(1 for o in out if o["best_rank"] == 1)
    hit3 = sum(1 for o in out if o["best_rank"] and o["best_rank"] <= 3)
    print(f"OLD-head probe: top1 {hit1}/{len(out)}, top3 {hit3}/{len(out)}")
    # compare to committed
    committed = json.load(open(f"{RESULTS}/ranks_e17_probe.json"))
    mism = sum(1 for a, b in zip(committed, out) if a["best_rank"] != b["best_rank"])
    print(f"vs committed ranks_e17_probe.json: {mism} rank mismatches of {len(out)}")
    if mism == 0:
        print("HARNESS OK — reproduces committed old probe ranks exactly")
    else:
        for a, b in zip(committed, out):
            if a["best_rank"] != b["best_rank"]:
                print(f"  MISMATCH {a['query'][:50]}: committed={a['best_rank']} replayed={b['best_rank']}")


if __name__ == "__main__":
    main()
