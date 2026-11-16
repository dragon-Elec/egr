#!/usr/bin/env python
"""Aggregate the bekko-vs-f2llm gate metrics from raw rank files.

Reads (gate-results/):
  ranks_bekko_{cosqa,probe,soqa}.json          (this lane)
  ranks_f2llm_{cosqa,probe,soqa}.json          (this lane; cosqa/probe are a
                                                harness cross-check of the
                                                committed eval-gate f2llm ranks)
  coreb_{bekko,f2llm}_t2c.json                 (python-cosine; summary embedded)
and, for the reference rows, the committed eval-gate files:
  ../ettin-reranker/results/eval-gate/ranks_f2llm_{cosqa,probe}.json

Prints a markdown table and writes metrics_gate.json. Metric definitions are
identical to metrics_fixed.py / metrics_hs1.py (top1/top3/rec@10/MRR + Wilson95).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = "/media/ray/data/maintainance/basic-RE/egr/bench/ettin-reranker/results/eval-gate"
sys.path.insert(0, HERE)
from bigate_lib import metrics, pool_a_records  # noqa: E402


def load(p):
    return pool_a_records(p) if os.path.exists(p) else None


def main():
    rows = {}
    # ---- Pool-A strata ------------------------------------------------
    print("| stratum | model | n | top1 | top3 | rec@10 | MRR | Wilson95 rec@10 |")
    print("|---|---|---|---|---|---|---|---|")
    for ds in ("cosqa", "probe", "soqa"):
        for model in ("bekko", "f2llm"):
            p = f"{HERE}/ranks_{model}_{ds}.json"
            r = load(p)
            if r is None:
                print(f"| {ds} | {model} | MISSING {os.path.basename(p)} | | | | | |")
                continue
            m = metrics(r)
            rows[f"{model}|{ds}"] = m
            print(f"| {ds} | {model} | {m['n']} | {m['r1']:.3f} | {m['r3']:.3f} | "
                  f"{m['r10']:.3f} | {m['mrr']:.3f} | [{m['ci10'][0]:.3f}, {m['ci10'][1]:.3f}] |")
        # committed f2llm reference (cosqa/probe only)
        ref = f"{GATE}/ranks_f2llm_{ds}.json"
        rr = load(ref)
        if rr is not None:
            m = metrics(rr)
            rows[f"f2llm-committed|{ds}"] = m
            print(f"| {ds} | f2llm(committed) | {m['n']} | {m['r1']:.3f} | {m['r3']:.3f} | "
                  f"{m['r10']:.3f} | {m['mrr']:.3f} | [{m['ci10'][0]:.3f}, {m['ci10'][1]:.3f}] |")

    # ---- CoREB (python-cosine, graded nDCG + rel2 recall) -------------
    print("\n## CoREB v2603 T2C (python-cosine; graded nDCG@10 + rel2 rec@10)\n")
    print("| model | n | graded ndcg@10 | rel2 recall@10 |")
    print("|---|---|---|---|")
    for model in ("bekko", "f2llm"):
        p = f"{HERE}/coreb_{model}_t2c.json"
        if not os.path.exists(p):
            print(f"| {model} | MISSING | | |")
            continue
        s = json.load(open(p))["summary"]
        rows[f"coreb|{model}"] = s
        print(f"| {model} | {s['n_scored']} | {s['graded_ndcg@10']:.4f} | {s['recall@10_rel2']:.4f} |")

    json.dump(rows, open(f"{HERE}/metrics_gate.json", "w"), indent=1)
    print(f"\nwrote {HERE}/metrics_gate.json")


if __name__ == "__main__":
    main()
