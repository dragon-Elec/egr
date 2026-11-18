#!/usr/bin/env python3
"""Rank metrics + paired comparisons for the window-locator probe.

Definitions fixed to the committed gate's (`bench/ettin-reranker/metrics_fixed.py`
convention) so numbers are directly comparable:
  top1/top3 = share of SCORED queries whose best expected-file rank is 1 / <=3
  rec@10    = share of scored queries whose best rank is <=10
  MRR       = mean(1/best_rank) over scored queries
A query whose expected file is absent from the candidate union is NOT scored
(that is a candidate-recall miss, which windowing cannot change); the count is
reported separately so the denominator is never silently shifted.
"""
import math


def summarize(records):
    """records: [{best_rank: int|None, ...}] -> metric dict."""
    scored = [r for r in records if r["best_rank"] is not None]
    n = len(scored)
    if n == 0:
        return {"n": 0, "n_total": len(records), "top1": 0.0, "top3": 0.0,
                "rec10": 0.0, "mrr": 0.0}
    return {
        "n": n,
        "n_total": len(records),
        "top1": sum(1 for r in scored if r["best_rank"] == 1) / n,
        "top3": sum(1 for r in scored if r["best_rank"] <= 3) / n,
        "rec10": sum(1 for r in scored if r["best_rank"] <= 10) / n,
        "mrr": sum(1.0 / r["best_rank"] for r in scored) / n,
        "hits": {
            "top1": sum(1 for r in scored if r["best_rank"] == 1),
            "top3": sum(1 for r in scored if r["best_rank"] <= 3),
            "rec10": sum(1 for r in scored if r["best_rank"] <= 10),
        },
    }


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def sign_test_p(better, worse):
    """Two-sided exact binomial sign test (discordant pairs only)."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def head_to_head(rows, key_a, key_b):
    """rows: [{key_a: rank|None, key_b: rank|None}] -> paired comparison.

    `better` requires BOTH ranked (a None on one side is a candidate-set miss,
    counted separately, never as an implicit win — that would reward a change
    for losing the answer entirely).
    """
    better = worse = same = unranked = 0
    for r in rows:
        a, b = r[key_a], r[key_b]
        if a is None or b is None:
            unranked += 1
            continue
        if b < a:
            better += 1
        elif b > a:
            worse += 1
        else:
            same += 1
    return {
        "improved": better,
        "worsened": worse,
        "unchanged": same,
        "one_side_absent": unranked,
        "p_two_sided": sign_test_p(better, worse),
        "n_discordant": better + worse,
    }
