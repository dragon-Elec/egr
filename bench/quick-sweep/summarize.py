#!/usr/bin/env python3
"""summarize.py — print top1/top3/MRR/latency per sweep setting."""
import json, glob, os, sys

out = sys.argv[1]
print(f"\n{'setting':<22}{'top1':>5}{'top3':>5}{'MRR':>8}{'miss':>5}{'total_s':>9}{'rerank_s':>9}  n")
for f in sorted(glob.glob(f"{out}/*.jsonl")):
    label = os.path.basename(f)[:-6]
    rows = [json.loads(l) for l in open(f) if l.strip()]
    n = len(rows)
    if not n:
        continue
    top1 = sum(1 for r in rows if r["rank"] == 1)
    top3 = sum(1 for r in rows if r["rank"] and r["rank"] <= 3)
    mrr = sum(1.0 / r["rank"] for r in rows if r["rank"]) / n
    miss = sum(1 for r in rows if r["rank"] is None)
    tot = sum(r["total_ms"] for r in rows) / n / 1000
    rr = sum(r["rerank_ms"] for r in rows) / n / 1000
    print(f"{label:<22}{top1:>5}{top3:>5}{mrr:>8.3f}{miss:>5}{tot:>9.2f}{rr:>9.2f}  {n}")
