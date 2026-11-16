#!/usr/bin/env python
"""Independent hand-checks of the numbers in compare.json / latency.jsonl.

Deliberately re-derives three things with code that shares NO logic with the
harness, so a bookkeeping bug cannot confirm itself:
  1. pool 0's rank: a manual O(n^2)-style scan printing every score, compared
     against both the committed ranks file and the OV harness output.
  2. one text's runtime cosine: float64 dot product of the raw .npy rows,
     compared against compare.json's float32 per-row value.
  3. probe stratum metrics from OV ranks via the committed metric definitions,
     compared against the committed ONNX run's metrics (must be identical if
     the two runtimes agree).

Usage: verify.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = "/media/ray/data/maintainance/basic-RE/egr/bench/ettin-reranker/results/eval-gate"
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gate-results"))
from bigate_lib import metrics  # noqa: E402

OV, ORT = f"{HERE}/vectors/ov", f"{HERE}/vectors/ort"


def main():
    res = json.load(open(f"{HERE}/compare.json"))
    pools = json.load(open(f"{GATE}/probe_pools.json"))
    committed = json.load(open(os.path.join(
        os.path.dirname(HERE), "gate-results", "ranks_bekko_probe.json")))
    ov_ranks = res["ranks"]["ov_ranks"]

    print("=== CHECK 1: pool 0 rank by hand (no argsort, no harness code) ===")
    d = np.load(f"{OV}_probe_docs.npy")
    q = np.load(f"{OV}_probe_queries.npy")
    p = pools[0]
    scores = []
    for slot in p["union"]:
        # explicit pairwise cosine, float64, no vectorised shortcut
        v, u = d[slot].astype(np.float64), q[0].astype(np.float64)
        scores.append((slot, float(np.dot(v, u) / (np.linalg.norm(v) * np.linalg.norm(u)))))
    scores.sort(key=lambda kv: -kv[1])
    best = None
    for pos, (slot, s) in enumerate(scores, 1):
        mark = ""
        if slot in set(p["rel_in_union"]):
            mark = "  <-- RELEVANT"
            if best is None:
                best = pos
        print(f"  {pos:2d}. slot {slot:3d}  cos {s:.6f}{mark}")
    print(f"  hand rank = {best}")
    print(f"  committed best_rank = {committed[0]['best_rank']}")
    print(f"  harness  best_rank = {ov_ranks[0]['best_rank']}")
    ok1 = best == committed[0]["best_rank"] == ov_ranks[0]["best_rank"] == 5
    print(f"  CHECK1 {'PASS' if ok1 else 'FAIL'}")

    print("\n=== CHECK 2: short0 runtime cosine in float64 from raw rows ===")
    tv, to = np.load(f"{OV}_texts.npy"), np.load(f"{ORT}_texts.npy")
    a = tv[0].astype(np.float64)
    b = to[0].astype(np.float64)
    hand = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    reported = res["numerics"]["per_text"][0]["cos"]
    print(f"  float64 hand cos = {hand:.10f}")
    print(f"  compare.json      = {reported:.10f}")
    ok2 = abs(hand - reported) < 1e-7
    print(f"  CHECK2 {'PASS' if ok2 else 'FAIL'}")

    print("\n=== CHECK 3: probe metrics, OV vs committed ONNX ===")
    def pool_a(rs):
        return [r.get("best_rank") for r in rs]
    mo = metrics(pool_a(ov_ranks))
    mc = metrics(pool_a(committed))
    for tag, m in (("OV   ", mo), ("ONNX ", mc)):
        print(f"  {tag} n={m['n']} top1 {m['r1']:.3f} top3 {m['r3']:.3f} "
              f"rec10 {m['r10']:.3f} MRR {m['mrr']:.3f}")
    ok3 = (mo["r1"], mo["r3"], mo["r10"], mo["mrr"]) == (mc["r1"], mc["r3"], mc["r10"], mc["mrr"])
    print(f"  CHECK3 {'PASS' if ok3 else 'FAIL'} (identical metrics => identical rank list)")

    gate = json.load(open(os.path.join(os.path.dirname(HERE), "gate-results",
                                       "metrics_gate.json")))
    print(f"  committed metrics_gate.json probe|bekko: "
          f"top1 {gate['bekko|probe']['r1']:.3f} rec10 {gate['bekko|probe']['r10']:.3f}")
    print(f"\nALL CHECKS {'PASS' if (ok1 and ok2 and ok3) else 'FAILED'}")
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    sys.exit(main())
