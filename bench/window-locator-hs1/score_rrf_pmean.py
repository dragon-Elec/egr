#!/usr/bin/env python3
"""RRF with a loader-free second leg. NO MODEL, NO INFERENCE — pure JSON.

Three fusions, all at the same cost as shipped arm A (one hs1 draw per
candidate; both second legs are static):

  RRF-maxsim  head rank  ⊕ MaxSim located-window rank     (already measured)
  RRF-pmean   head rank  ⊕ mean-pool leg rank            (this lane's question)
  RRF-static  head rank  ⊕ stage-1 static_top rank       (zero new concepts)

The mean-pool leg is defined with a stated compromise, recorded in
PREREG_RRF_PMEAN.md: `pmean_conf` is banked for only the 461 windowed
candidates, so the other 610 fall back to their position in `static_top`. The
fallback count is printed so the reader can judge how much of the leg is real
mean-pool signal.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def metrics(ranks):
    v = [r for r in ranks if r is not None]
    n = len(v)
    if not n:
        return dict(n=0, top1=0, top3=0, rec10=0, mrr=0.0)
    return dict(n=n, top1=sum(1 for x in v if x == 1),
                top3=sum(1 for x in v if x <= 3),
                rec10=sum(1 for x in v if x <= 10),
                mrr=sum(1.0 / x for x in v) / n)


def ranks_of(scores):
    """{slot: rank} 1-based by descending score, stable on ties."""
    return {s: i for i, (s, _) in enumerate(
        sorted(scores.items(), key=lambda kv: -kv[1]), 1)}


def rrf(ra, rb, k=60):
    worst = max(list(ra.values()) + list(rb.values())) + 1
    return {s: 1.0 / (k + ra.get(s, worst)) + 1.0 / (k + rb.get(s, worst))
            for s in set(ra) | set(rb)}


def rank_in(sc, names, targets):
    for pos, (s, _) in enumerate(sorted(sc.items(), key=lambda kv: -kv[1]), 1):
        if names[s] in targets:
            return pos
    return None


def spearman(a, b):
    """Rank correlation over aligned vectors."""
    if len(a) < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    bank = json.load(open(sys.argv[1]))
    pools = json.load(open(sys.argv[2]))
    ref = {r["idx"]: r for r in json.load(open(sys.argv[3]))["records"]}
    scored = sorted(i for i, r in ref.items() if r.get("rank_A") is not None)
    recs = {r["idx"]: r for r in bank["records"] if r["idx"] in scored}

    print(f"artifact: {bank['artifact']}")
    print(f"{sum(len(r['candidates']) for r in recs.values())} candidates "
          f"over {len(scored)} scored queries")
    print("NO MODEL LOADED — every number below is from banked JSON.\n")

    arms = ("A", "RRF-maxsim", "RRF-pmean", "RRF-pmean-logit", "RRF-static")
    ranks = {k: [] for k in arms}
    pairs = {k: 0 for k in arms}
    moved = {k: [] for k in arms}
    sp_max, sp_pmean, sp_static = [], [], []
    pmean_real = pmean_fallback = 0

    for qi in scored:
        r = recs[qi]
        pl = pools["pools"][qi]
        union = pl["union"]
        names, targets = r["names"], r["targets"]

        heads = {c["slot"]: c["head_logit"] for c in r["candidates"]}
        maxsim = {c["slot"]: c["maxsim_logit"] for c in r["candidates"]}

        # ---- B-pmean: the mean-pool leg, built as RANKS -------------------
        # A first version of this mixed two scales in one score dict (negative
        # stage-1 ranks beside positive cosines), which put every windowed
        # candidate above every short one by construction -- an artifact, not a
        # result. RRF consumes RANKS, so the leg is built as a rank directly:
        #
        #   * windowed candidates  -> ranked by their mean-pool cosine
        #   * non-windowed         -> ranked by their stage-1 position
        #
        # and the two rank sets are then merged by INTERLEAVING on the only
        # commensurable thing available: each candidate's position within its
        # own group (quantile), so neither group is systematically favoured.
        # That is still a compromise, and the composition is printed.
        st_order = [x if not isinstance(x, list) else x[0]
                    for x in pl["static_top"]]
        st_rank = {u: i for i, u in enumerate(st_order, 1)}
        pm_num = [c for c in r["candidates"] if c["pmean_conf"] == c["pmean_conf"]]
        pm_nan = [c for c in r["candidates"] if c["pmean_conf"] != c["pmean_conf"]]
        pmean_rank: dict = {}
        # windowed: sort by cosine desc
        for i, c in enumerate(sorted(pm_num, key=lambda c: -c["pmean_conf"]), 1):
            pmean_rank[c["slot"]] = i
        # non-windowed: sort by stage-1 position asc
        for i, c in enumerate(sorted(pm_nan,
                                     key=lambda c: st_rank.get(union[c["slot"]], 999)), 1):
            pmean_rank[c["slot"]] = i
        # interleave: map each group's intra-group rank to a fractional total
        # rank so group A's 1st is 1, group B's 1st is 2, A's 2nd is 3, ...
        n_a, n_b = len(pm_num), len(pm_nan)
        merged = {}
        ia = ib = 1
        for pos in range(1, n_a + n_b + 1):
            take_a = (ia <= n_a) and (ib > n_b or ia / (n_a + 1) <= ib / (n_b + 1))
            if take_a:
                for c in pm_num:
                    if pmean_rank[c["slot"]] == ia:
                        merged[c["slot"]] = pos
                ia += 1
            else:
                for c in pm_nan:
                    if pmean_rank[c["slot"]] == ib:
                        merged[c["slot"]] = pos
                ib += 1
        pmean_rank = merged
        pmean_score = {s: -float(rk) for s, rk in pmean_rank.items()}
        pmean_real += n_a
        pmean_fallback += n_b
        # B-static: pure stage-1 order
        static_score = {c["slot"]: -float(st_rank.get(union[c["slot"]], len(union) + 1))
                        for c in r["candidates"]}

        hrank = ranks_of(heads)
        mrank = ranks_of(maxsim)
        prank = ranks_of(pmean_score)
        srank = ranks_of(static_score)

        f_max = rrf(hrank, mrank)
        f_pmean = rrf(hrank, prank)
        # Fourth leg: hs1's OWN logit on the pmean-picked window. Only the 442
        # windowed candidates have such a window; the rest are absent from the
        # leg and take the worst-rank penalty, which is why its pair cost is
        # understated at 1.0x (an honest version would score a second text for
        # every short candidate too). Reported for completeness only.
        f_pmean_logit = rrf(hrank, ranks_of({c["slot"]: c["pmean_logit"]
                                             for c in r["candidates"]}))
        f_static = rrf(hrank, srank)

        ranks["A"].append(rank_in(heads, names, targets))
        for key, fused in (("RRF-maxsim", f_max), ("RRF-pmean", f_pmean),
                           ("RRF-pmean-logit", f_pmean_logit),
                           ("RRF-static", f_static)):
            ranks[key].append(rank_in(fused, names, targets))
            pairs[key] += len(heads)
        pairs["A"] += len(heads)

        # leg-leg spearman within this query (negative-signed so "higher is
        # better" for every leg, matching how the ranks were built)
        slots = [c["slot"] for c in r["candidates"]]
        sp_max.append(spearman([heads[s] for s in slots], [maxsim[s] for s in slots]))
        sp_pmean.append(spearman([heads[s] for s in slots], [pmean_score[s] for s in slots]))
        sp_static.append(spearman([heads[s] for s in slots], [static_score[s] for s in slots]))

        for key in ("RRF-maxsim", "RRF-pmean", "RRF-pmean-logit", "RRF-static"):
            if ranks[key][-1] != ranks["A"][-1]:
                moved[key].append((qi, ranks["A"][-1], ranks[key][-1]))

    # ---------------- table ------------------------------------------------
    base = pairs["A"] / len(scored)
    print(f"{'arm':12s} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8} "
          f"{'pairs/q':>8} {'x ship':>7} {'queries moved':>14}")
    table = {}
    for k in arms:
        m = metrics(ranks[k])
        pq = pairs[k] / len(scored)
        table[k] = dict(metrics=m, pairs_q=pq, moved=len(moved[k]))
        print(f"{k:12s} {m['top1']:>4}/{m['n']:<3} {m['top3']:>4}/{m['n']:<3} "
              f"{m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} {pq:8.1f} "
              f"{pq/base:7.2f} {len(moved[k]):>14}")

    print(f"\nmean-pool leg composition: {pmean_real} candidates by mean-pool "
          f"cosine, {pmean_fallback} by stage-1 position (fallback)")
    print(f"leg-leg Spearman vs head (median over queries): "
          f"maxsim {np.median(sp_max):+.3f}  pmean {np.median(sp_pmean):+.3f}  "
          f"static {np.median(sp_static):+.3f}")

    # ---------------- criteria --------------------------------------------
    a, rp = table["A"]["metrics"], table["RRF-pmean"]["metrics"]
    c1 = rp["rec10"] >= 46 and rp["top1"] >= 36
    inert = table["RRF-pmean"]["moved"] == 0
    print("\nCRITERIA")
    print(f"  C1 RRF-pmean: found {rp['rec10']} (need >=46), top1 {rp['top1']} "
          f"(need >=36) -> {'PASS' if c1 else 'FAIL'}")
    print(f"  C2 legs: pmean {np.median(sp_pmean):+.3f} vs maxsim "
          f"{np.median(sp_max):+.3f} -> "
          f"{'HIGHER (fusion weaker)' if np.median(sp_pmean) > np.median(sp_max) else 'lower'}")
    print(f"  C4 inertness: {table['RRF-pmean']['moved']} queries changed rank -> "
          f"{'INERT (null)' if inert else 'not inert'}")
    print("\n  C3 the three lost queries:")
    for qi in (9, 17, 40):
        print(f"    idx {qi:>2}: A={ref[qi]['rank_A']}  " + "  ".join(
            f"{k}={next((r[2] for r in moved[k] if r[0] == qi), ref[qi]['rank_A'])}"
            for k in ("RRF-maxsim", "RRF-pmean", "RRF-pmean-logit", "RRF-static")))

    json.dump({"artifact": bank["artifact"], "table": table,
               "leg_spearman_median": {"maxsim": float(np.median(sp_max)),
                                       "pmean": float(np.median(sp_pmean)),
                                       "static": float(np.median(sp_static))},
               "pmean_leg": {"mean": pmean_real, "static_fallback": pmean_fallback},
               "moved": {k: moved[k] for k in moved},
               "criteria": {"C1": c1, "C2_pmean_higher":
                            bool(np.median(sp_pmean) > np.median(sp_max)),
                            "C4_inert": inert}},
              open(sys.argv[4], "w"), indent=1)
    print(f"\nwrote {sys.argv[4]}")


if __name__ == "__main__":
    main()
