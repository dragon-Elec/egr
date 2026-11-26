#!/usr/bin/env python3
"""CoREB T2C scorer — ONE implementation, used for validation and for new models.

Metric definitions are copied line-for-line from bench/coreb/run_baseline.py
(the banked baseline) and bench/bekko-embedding-v1/gate-results/coreb_bigate.py
(the banked embedder-only gate); those two agree with each other and differ only
in where the ranked list comes from. This module exists so the new lane scores
WITH that code instead of a re-typed third copy:

  graded nDCG@10 : gain rel=2 -> 2.0, rel=1 -> 0.5 (hard negative, not a positive),
                   DCG with log2 discount, ideal = top-k gains of the qrel sorted desc.
  recall@10_rel2 : (# distinct rel=2 docs in top-10, capped at the pool size) / (# rel=2),
                   only over queries that HAVE a rel=2 doc.

Two inputs are supported, and both go through the same scoring call:

  banked   : bench/coreb/results/baseline_v2603_t2c.jsonl (egr quick, per-query
             "ranked" list of code_ids). Must reproduce 0.2607 nDCG.
  embedded : a results JSON from run_coreb.py ({"summary":..., "ranked":[{query_id,
             ranked}]}) — same qrels, ranked by bi-encoder cosine.

Usage:
  python3 bench/hs-embed-1/score.py --banked          # sanity gate on f2llm
  python3 bench/hs-embed-1/score.py --json results/hs-embed-1-dim384.json
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BANKED = os.path.join(REPO, "bench/coreb/results/baseline_v2603_t2c.jsonl")
PAYLOAD = os.path.join(HERE, "coreb_v2603.json")

# Banked numbers the gate is checked against. nDCG is the gate value the task
# names; the recall here is what the banked BASELINE.md printed (0.3206), and the
# task text quotes 0.3193 — both are checked and the difference reported.
BANKED_NDCG = 0.2607
BANKED_RECALL = 0.3206
TASK_RECALL = 0.3193


def dcg(gains: list[float]) -> float:
    """Discounted cumulative gain, log2 discount. Identical to run_baseline.py."""
    return sum(g / (1.0 if i == 0 else math.log2(i + 1)) for i, g in enumerate(gains))


def load_payload(path: str = PAYLOAD) -> tuple[list[dict], list[dict], dict]:
    d = json.load(open(path))
    rel_by_q: dict[str, dict[str, int]] = {}
    for r in d["qrels"]:
        rel_by_q.setdefault(r["query_id"], {})[r["doc_id"]] = int(r["relevance"])
    return d["queries"], d["corpus"], rel_by_q


def score(records: list[dict], rel_by_q: dict[str, dict[str, int]],
          subtype: dict[str, str], k: int = 10) -> dict:
    """Score ranked lists. `records` = [{query_id, ranked: [doc_id,...]}, ...]."""
    ndcgs: list[float] = []
    recalls: list[float] = []
    by_type: dict[str, list[float]] = {}
    for r in records:
        rels = rel_by_q.get(r["query_id"], {})
        if not rels:
            continue
        gains_all = sorted(rels.values(), reverse=True)
        gmap = {2: 2.0, 1: 0.5}
        got = [gmap.get(rels.get(d), 0.0) for d in r["ranked"][:k]]
        ideal = [gmap[g] for g in gains_all[:k]]
        d_, i_ = dcg(got), dcg(ideal)
        nd = d_ / i_ if i_ > 0 else 0.0
        ndcgs.append(nd)
        rel2 = {d for d, g in rels.items() if g == 2}
        rc = 0.0
        if rel2:
            # unique docs: identical rule to run_baseline.py, which had to cap a
            # repeated doc_id at the pool size after one query scored 2.0 on a 1-doc pool.
            hit = len({d for d in r["ranked"][:k] if d in rel2})
            rc = min(hit, len(rel2)) / len(rel2)
            recalls.append(rc)
        t = subtype.get(r["query_id"]) or "unknown"
        acc = by_type.setdefault(t, [0, 0.0, 0.0, 0])
        acc[0] += 1
        acc[1] += nd
        acc[2] += rc
        acc[3] += 1 if rel2 else 0

    mean = lambda x: sum(x) / len(x) if x else 0.0  # noqa: E731
    return {
        "n_queries": len(records),
        "n_scored": len(ndcgs),
        "graded_ndcg@10": round(mean(ndcgs), 4),
        "recall@10_rel2": round(mean(recalls), 4),
        "per_sub_query_type": [
            {
                "sub_query_type": t,
                "n": v[0],
                "graded_ndcg@10": round(v[1] / v[0], 4),
                "recall@10_rel2": round(v[2] / v[3], 4) if v[3] else 0.0,
                "n_rel2": v[3],
            }
            for t, v in sorted(by_type.items())
        ],
    }


def load_banked() -> list[dict]:
    return [json.loads(l) for l in open(BANKED) if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banked", action="store_true", help="rescore the egr quick baseline JSONL")
    ap.add_argument("--json", help="a run_coreb.py results file")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()

    queries, _, rel_by_q = load_payload()
    subtype = {q["query_id"]: q["sub_query_type"] for q in queries}

    if a.banked:
        recs = [{"query_id": r["query_id"], "ranked": r.get("ranked", [])} for r in load_banked()]
        s = score(recs, rel_by_q, subtype, a.k)
        print(json.dumps(s, indent=1))
        dn = abs(s["graded_ndcg@10"] - BANKED_NDCG)
        dr = abs(s["recall@10_rel2"] - BANKED_RECALL)
        dr_task = abs(s["recall@10_rel2"] - TASK_RECALL)
        print(f"\ndelta vs banked nDCG {BANKED_NDCG}: {dn:.4f}")
        print(f"delta vs banked recall {BANKED_RECALL}: {dr:.4f}   "
              f"vs task-quoted {TASK_RECALL}: {dr_task:.4f}")
        ok = dn <= 1e-3 and min(dr, dr_task) <= 1e-3
        print("SANITY GATE:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    if a.json:
        d = json.load(open(a.json))
        s = score(d["ranked"], rel_by_q, subtype, a.k)
        print(json.dumps(s, indent=1))
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
