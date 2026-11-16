#!/usr/bin/env python
"""Offline comparison: no model, no runtime -- pure numpy over the .npy dumps.

Answers three questions in one pass:
  1. sanity   -- do the reference sims (0.68 AWS / 0.15 cooking) hold on BOTH runtimes?
  2. numerics -- per-text cosine between runtimes, min/mean (the "do results
                 change" question at the vector level)
  3. ranks    -- probe stratum ranks from OV vs the committed ONNX ranks:
                 n_top1_change / n_rec10_change. Near-tie reordering is the
                 poison class for an embedding store, so this is the real gate.

Usage: compare.py --ov /path/ov --ort /path/ort
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = "/media/ray/data/maintainance/basic-RE/egr/bench/ettin-reranker/results/eval-gate"
COMMITTED = "/media/ray/data/maintainance/basic-RE/egr/bench/bekko-embedding-v1/gate-results/ranks_bekko_probe.json"


def probe_ranks(pools, docs_vec, q_vecs):
    """Replicate run_bigate.run_probe exactly: union subset -> argsort -> best rel rank."""
    out = []
    for i, p in enumerate(pools):
        union = p["union"]
        sc = docs_vec[union] @ q_vecs[i]
        order = np.argsort(-sc)
        relset = set(p["rel_in_union"])
        best = None
        for rank_pos, idx in enumerate(order, 1):
            if union[idx] in relset:
                best = rank_pos
                break
        out.append({"query": p["query"], "targets": p["targets"], "best_rank": best,
                    "n_union": len(union), "n_rel": len(p["rel_in_union"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ov", required=True)
    ap.add_argument("--ort", required=True)
    ap.add_argument("--out", default=f"{HERE}/compare.json")
    a = ap.parse_args()

    payload = json.load(open(f"{HERE}/texts.json"))
    recs = payload["texts"]
    res = {}

    # ---- 1. sanity --------------------------------------------------------
    sq, sd = np.load(f"{a.ov}_sanity_q.npy"), np.load(f"{a.ov}_sanity_d.npy")
    oq, od = np.load(f"{a.ort}_sanity_q.npy"), np.load(f"{a.ort}_sanity_d.npy")
    res["sanity"] = {
        "ov_sims": [float(x) for x in sd @ sq],
        "ort_sims": [float(x) for x in od @ oq],
        "doc_pairwise_cos": [float(x) for x in np.sum(sd * od, axis=1)],
    }

    # ---- 2. numerics ------------------------------------------------------
    tv, to = np.load(f"{a.ov}_texts.npy"), np.load(f"{a.ort}_texts.npy")
    if tv.shape != to.shape:
        raise SystemExit(f"shape mismatch {tv.shape} vs {to.shape}")
    cos = np.sum(tv * to, axis=1)  # rows are L2-normalised already
    per = [{"label": r["label"], "bucket": r["bucket"], "ntok": r["ntok_used"],
            "cos": float(c)} for r, c in zip(recs, cos)]
    res["numerics"] = {
        "per_text": per,
        "min_cos": float(cos.min()),
        "mean_cos": float(cos.mean()),
        "argmin": recs[int(cos.argmin())]["label"],
        "n_below_0.9999": int((cos < 0.9999).sum()),
        "n_below_0.999": int((cos < 0.999).sum()),
        "n_below_0.99": int((cos < 0.99).sum()),
    }
    by_bucket = {}
    for r, c in zip(recs, cos):
        by_bucket.setdefault(r["bucket"], []).append(float(c))
    res["numerics"]["by_bucket"] = {k: {"n": len(v), "min": min(v), "mean": float(np.mean(v))}
                                    for k, v in by_bucket.items()}

    # ---- 3. probe ranks ---------------------------------------------------
    pools = json.load(open(f"{GATE}/probe_pools.json"))
    ov_d, ov_q = np.load(f"{a.ov}_probe_docs.npy"), np.load(f"{a.ov}_probe_queries.npy")
    ort_d, ort_q = np.load(f"{a.ort}_probe_docs.npy"), np.load(f"{a.ort}_probe_queries.npy")
    ov_ranks = probe_ranks(pools, ov_d, ov_q)
    ort_ranks = probe_ranks(pools, ort_d, ort_q)
    committed = json.load(open(COMMITTED))

    doc_cos = np.sum(ov_d * ort_d, axis=1)
    q_cos = np.sum(ov_q * ort_q, axis=1)

    def diff(base, cand):
        top1 = rec10 = 0
        changed = []
        for i, (b, c) in enumerate(zip(base, cand)):
            bb, cc = b.get("best_rank"), c.get("best_rank")
            if bb == cc:
                continue
            changed.append((i, b["query"], bb, cc))
            b_hit1, c_hit1 = bb == 1, cc == 1
            b_hit10 = bb is not None and bb <= 10
            c_hit10 = cc is not None and cc <= 10
            top1 += int(b_hit1 != c_hit1)
            rec10 += int(b_hit10 != c_hit10)
        return {"n": len(base), "n_best_rank_change": len(changed),
                "n_top1_change": top1, "n_rec10_change": rec10,
                "changed": [{"i": i, "query": q, "base": bb, "cand": cc}
                            for i, q, bb, cc in changed]}

    res["ranks"] = {
        "ov_vs_committed": diff(committed, ov_ranks),
        "ov_vs_ort_now": diff(ort_ranks, ov_ranks),
        "ort_now_vs_committed": diff(committed, ort_ranks),
        "doc_cos_min": float(doc_cos.min()), "doc_cos_mean": float(doc_cos.mean()),
        "query_cos_min": float(q_cos.min()), "query_cos_mean": float(q_cos.mean()),
        "ov_ranks": ov_ranks, "ort_ranks": ort_ranks,
    }

    json.dump(res, open(a.out, "w"), indent=1)

    print("=== SANITY (want AWS ~0.68/0.70, cooking ~0.15/0.17) ===")
    print(f"  OV  sims {['%.4f' % x for x in res['sanity']['ov_sims']]}")
    print(f"  ORT sims {['%.4f' % x for x in res['sanity']['ort_sims']]}")
    print(f"  per-doc cos(OV,ORT) {['%.8f' % x for x in res['sanity']['doc_pairwise_cos']]}")
    n = res["numerics"]
    print("\n=== NUMERICS (20 texts, OV vs ORT, both L2-normalised) ===")
    print(f"  min {n['min_cos']:.8f}  mean {n['mean_cos']:.8f}  argmin {n['argmin']}")
    print(f"  below 0.9999: {n['n_below_0.9999']}/20 | below 0.999: {n['n_below_0.999']}/20"
          f" | below 0.99: {n['n_below_0.99']}/20")
    for k, v in n["by_bucket"].items():
        print(f"    {k:6s} n={v['n']:2d} min {v['min']:.8f} mean {v['mean']:.8f}")
    print("\n=== PROBE RANKS (n=50, pool-A subset, argsort) ===")
    for k in ("ov_vs_committed", "ov_vs_ort_now", "ort_now_vs_committed"):
        d = res["ranks"][k]
        print(f"  {k:24s} n={d['n']} best_rank_change={d['n_best_rank_change']} "
              f"top1_change={d['n_top1_change']} rec10_change={d['n_rec10_change']}")
    r = res["ranks"]
    print(f"  doc cos min {r['doc_cos_min']:.8f} mean {r['doc_cos_mean']:.8f}")
    print(f"  query cos min {r['query_cos_min']:.8f} mean {r['query_cos_mean']:.8f}")
    for c in res["ranks"]["ov_vs_committed"]["changed"]:
        print(f"    changed: [{c['i']}] {c['query'][:50]!r} {c['base']} -> {c['cand']}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
