#!/usr/bin/env python
"""Per-stratum metrics for hs-rerank-1 vs ettin-17m-fixed vs f2llm-80m on the SAME
three strata, plus head-to-head fixes/breaks vs BOTH incumbents. Reuses the exact
metric definitions of bench/ettin-reranker/metrics_fixed.py (top1/top3/rec@10/MRR
on pool_a; best_rank on the probe stratum; Wilson95 on rec@10). Does NOT touch or
re-run the committed ettin/f2llm ranks — it only reads them.

Writes bench/hs-rerank-1/results/metrics.json and prints a markdown table.
"""
import json, math, os

EGR = "/media/ray/data/maintainance/basic-RE/egr"
GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"
HS = f"{EGR}/bench/hs-rerank-1/results"


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - w) / d, (c + w) / d]


def pool_a_records(path):
    r = json.load(open(path))
    out = []
    for rec in r:
        if "pool_a" in rec:
            pa = rec["pool_a"]
            if isinstance(pa, dict):
                out.append(None if pa.get("rel_absent") else pa.get("rank"))
            else:
                out.append(pa)
        else:  # probe shape
            out.append(rec.get("best_rank"))
    return out


def metrics(ranks):
    n_total = len(ranks)
    scored = [x for x in ranks if x is not None]
    n = len(scored)
    if n == 0:
        return {"n": 0, "n_total": n_total, "r1": 0.0, "r3": 0.0, "r10": 0.0, "mrr": 0.0,
                "ci10": [0.0, 1.0], "n_scored": 0}
    r1 = sum(1 for x in scored if x <= 1) / n
    r3 = sum(1 for x in scored if x <= 3) / n
    r10 = sum(1 for x in scored if x <= 10) / n
    mrr = sum(1.0 / x for x in scored) / n
    k10 = sum(1 for x in scored if x <= 10)
    return {"n": n, "n_total": n_total, "r1": r1, "r3": r3, "r10": r10, "mrr": mrr,
            "ci10": wilson(k10, n), "n_scored": n, "hits10": k10}


def main():
    strata = {
        "cosqa": {"hs1": f"{HS}/ranks_hs1_cosqa.json",
                  "f2llm": f"{GATE}/ranks_f2llm_cosqa.json",
                  "ettin-fixed": f"{GATE}/ranks_e17_cosqa_fixed.json"},
        "csn_py": {"hs1": f"{HS}/ranks_hs1_csn_py.json",
                   "f2llm": f"{GATE}/ranks_f2llm_csn_py.json",
                   "ettin-fixed": f"{GATE}/ranks_e17_csn_py_fixed.json"},
        "probe": {"hs1": f"{HS}/ranks_hs1_probe.json",
                  "f2llm": f"{GATE}/ranks_f2llm_probe.json",
                  "ettin-fixed": f"{GATE}/ranks_e17_probe_fixed.json"},
    }
    out = {}
    print("| stratum | model | n | top1 | top3 | rec@10 | MRR | Wilson95 rec@10 |")
    print("|---|---|---|---|---|---|---|---|")
    for ds, models in strata.items():
        for label in ("hs1", "ettin-fixed", "f2llm"):
            p = models[label]
            if not os.path.exists(p):
                print(f"| {ds} | {label} | MISSING {p} | | | | | |")
                continue
            r = pool_a_records(p)
            m = metrics(r)
            out[f"{label}|{ds}"] = m
            print(f"| {ds} | {label} | {m['n']} | {m['r1']:.3f} | {m['r3']:.3f} | "
                  f"{m['r10']:.3f} | {m['mrr']:.3f} | [{m['ci10'][0]:.3f}, {m['ci10'][1]:.3f}] |")

    print("\n## head-to-head fixes/breaks (<=3 = hit; thr>3 & other<=3)\n")
    print("| stratum | hs1 vs ettin-fixed fix/break | hs1 vs f2llm fix/break |")
    print("|---|---|---|")
    for ds, models in strata.items():
        if not all(os.path.exists(p) for p in models.values()):
            print(f"| {ds} | MISSING | |"); continue
        hs = pool_a_records(models["hs1"])
        ef = pool_a_records(models["ettin-fixed"])
        f2 = pool_a_records(models["f2llm"])
        def h2h(a, b):
            fix = brk = 0
            for x, y in zip(a, b):  # a = challenger(hs1), b = incumbent
                if x is None or y is None:
                    continue
                if x <= 3 and y > 3:
                    fix += 1
                if y <= 3 and x > 3:
                    brk += 1
            return fix, brk
        f_e, b_e = h2h(hs, ef)
        f_f, b_f = h2h(hs, f2)
        print(f"| {ds} | {f_e} / {b_e} | {f_f} / {b_f} |")
        out[f"h2h_vs_ettin|{ds}"] = {"fix": f_e, "break": b_e}
        out[f"h2h_vs_f2llm|{ds}"] = {"fix": f_f, "break": b_f}

    json.dump(out, open(f"{HS}/metrics.json", "w"), indent=1)
    print(f"\nwrote {HS}/metrics.json")


if __name__ == "__main__":
    main()
