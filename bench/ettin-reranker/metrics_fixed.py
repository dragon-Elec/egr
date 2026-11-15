#!/usr/bin/env python
"""Compute per-stratum metrics (top1/top3/rec@10/MRR + Wilson95 on rec@10) for
f2llm (committed, unaffected) vs ettin-17m old-buggy vs ettin-17m fixed, and the
head-to-head fixes/breaks plus the rank-2 cohort outcome.

Reads:
  bench/ettin-reranker/results/eval-gate/ranks_f2llm_{probe,cosqa,csn_py}.json   (baseline)
  .../ranks_e17_{probe,cosqa,csn_py}.json                                       (old buggy)
  .../ranks_e17_{probe,cosqa,csn_py}_fixed.json                                 (new)
Writes: metrics_fixed.json, prints a markdown delta table.
"""
import json, math, os, sys

RESULTS = "/media/ray/data/maintainance/basic-RE/egr/bench/ettin-reranker/results/eval-gate"


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - w) / d, (c + w) / d]


def pool_a_records(path):
    """normalize to a list of pool_a ranks (None if rel absent / missing)."""
    r = json.load(open(path))
    out = []
    for rec in r:
        if "pool_a" in rec:
            pa = rec["pool_a"]
            if isinstance(pa, dict):
                out.append(None if pa.get("rel_absent") else pa.get("rank"))
            else:
                out.append(pa)
        else:  # probe shape uses best_rank
            out.append(rec.get("best_rank"))
    return out


def metrics(ranks):
    n_total = len(ranks)
    scored = [x for x in ranks if x is not None]
    n = len(scored)
    if n == 0:
        return {"n": 0, "r1": 0.0, "r3": 0.0, "r10": 0.0, "mrr": 0.0, "ci10": [0.0, 1.0],
                "n_scored": 0, "n_total": n_total}
    r1 = sum(1 for x in scored if x <= 1) / n
    r3 = sum(1 for x in scored if x <= 3) / n
    r10 = sum(1 for x in scored if x <= 10) / n
    mrr = sum(1.0 / x for x in scored) / n
    k10 = sum(1 for x in scored if x <= 10)
    return {"n": n, "r1": r1, "r3": r3, "r10": r10, "mrr": mrr,
            "ci10": wilson(k10, n), "n_scored": n, "n_total": n_total}


def load(name):
    p = f"{RESULTS}/{name}"
    return pool_a_records(p) if os.path.exists(p) else None


def main():
    strata = {
        "cosqa": ("ranks_f2llm_cosqa.json", "ranks_e17_cosqa.json", "ranks_e17_cosqa_fixed.json"),
        "csn_py": ("ranks_f2llm_csn_py.json", "ranks_e17_csn_py.json", "ranks_e17_csn_py_fixed.json"),
        "probe": ("ranks_f2llm_probe.json", "ranks_e17_probe.json", "ranks_e17_probe_fixed.json"),
    }
    out = {}
    print("# delta table (pool A / probe-stratum best_rank)\n")
    print("| stratum | model | n | top1 | top3 | rec@10 | MRR | Wilson95 rec@10 |")
    print("|---|---|---|---|---|---|---|---|")
    for ds, (f2, eold, efix) in strata.items():
        for label, path in (("f2llm", f2), ("ettin-old", eold), ("ettin-fixed", efix)):
            r = load(path)
            if r is None:
                print(f"| {ds} | {label} | MISSING {path} | | | | | |")
                continue
            m = metrics(r)
            out[f"{label}|{ds}"] = m
            print(f"| {ds} | {label} | {m['n']} | {m['r1']:.3f} | {m['r3']:.3f} | "
                  f"{m['r10']:.3f} | {m['mrr']:.3f} | [{m['ci10'][0]:.3f}, {m['ci10'][1]:.3f}] |")

    # head-to-head fixes/breaks (fixed vs f2llm) and old-vs-fixed
    print("\n## head-to-head (ettin-fixed vs f2llm): f2llm>3 & ettin<=3 = fix; ettin>3 & f2llm<=3 = break\n")
    print("| stratum | fixes | breaks |")
    print("|---|---|---|")
    for ds, (f2, eold, efix) in strata.items():
        f2r = load(f2); fixr = load(efix)
        if f2r is None or fixr is None:
            print(f"| {ds} | MISSING | |"); continue
        fixes = breaks = 0
        for a, b in zip(f2r, fixr):
            if a is None or b is None:
                continue
            if a > 3 and b <= 3:
                fixes += 1
            if b > 3 and a <= 3:
                breaks += 1
        print(f"| {ds} | {fixes} | {breaks} |")
        out[f"h2h_fix|{ds}"] = fixes
        out[f"h2h_break|{ds}"] = breaks

    # rank-2 cohort (cosqa, old buggy rank==2)
    print("\n## rank-2 cohort (cosqa, old ettin sat at rank 2)\n")
    old = load("ranks_e17_cosqa.json"); fix = load("ranks_e17_cosqa_fixed.json")
    f2c = load("ranks_f2llm_cosqa.json")
    qs = json.load(open(f"{RESULTS}/ranks_e17_cosqa.json"))
    moved = []
    if old and fix:
        for i, (o, f) in enumerate(zip(old, fix)):
            if o == 2:
                moved.append((i, qs[i]["query"], o, f, f2c[i] if f2c else None))
        for i, query, o, f, fc in moved:
            print(f"  idx {i:3d} old=2 fixed={f} f2llm={fc}  | {query[:60]}")
        improved = sum(1 for _, _, o, f, _ in moved if f is not None and f < o)
        worsened = sum(1 for _, _, o, f, _ in moved if f is None or f > o)
        same = len(moved) - improved - worsened
        print(f"  -> {len(moved)} cohort: improved(<2) {improved}, same(==2) {same}, worsened(>2/absent) {worsened}")
        out["cosqa_rank2_cohort"] = {"n": len(moved), "improved": improved, "same": same, "worsened": worsened,
                                     "detail": [{"idx": i, "query": q, "old": o, "fixed": f, "f2llm": fc}
                                                for i, q, o, f, fc in moved]}

    with open(f"{RESULTS}/metrics_fixed.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {RESULTS}/metrics_fixed.json")


if __name__ == "__main__":
    main()
