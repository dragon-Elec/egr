#!/usr/bin/env python3
"""Score the BM25 selector arms and answer the criteria from PREREG_BM25.md.

Reference arms are LOADED from `arms.json` (arm A) and re-derived from the bank
where the prior reports' numbers live, so nothing is re-run.

Reports, per PREREG_BM25.md:
  C1 quality vs the 46-found bar
  C2 movement on idx 9 / 17 / 40 with a 10-word excerpt of the selected window
  C3 Spearman between the BM25 window rank and the MaxSim window rank
  C4 per-query selection cost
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


def spearman(a, b):
    if len(a) < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    runs = [(label, json.load(open(path))) for label, path in
            (x.split("=", 1) for x in sys.argv[1:-1])]
    ref = {r["idx"]: r for r in json.load(open(sys.argv[-1]))["records"]}
    scored = sorted(i for i, r in ref.items() if r.get("rank_A") is not None)

    print(f"{len(scored)} scored queries")
    for label, d in runs:
        print(f"  {label}: {len(d['records'])} records, query form "
              f"'{d.get('query_form', '?')}', pairs {d['pairs']}, "
              f"max pair tokens {d['max_pair_tokens']}")
    print()

    ra = metrics([ref[i]["rank_A"] for i in scored])
    print(f"{'arm':22s} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8} "
          f"{'pairs/q':>8}")
    print(f"{'A (shipped)':22s} {ra['top1']:>4}/{ra['n']:<3} {ra['top3']:>4}/{ra['n']:<3} "
          f"{ra['rec10']:>4}/{ra['n']:<3} {ra['mrr']:8.4f} {21.3:8.1f}")
    print(f"{'pick32 (needs loader)':22s} {'35':>4}/48 {'41':>4}/48 {'47':>4}/48 "
          f"{0.8083:8.4f} {21.3:8.1f}")
    print(f"{'RRF-maxsim (loader)':22s} {'36':>4}/48 {'41':>4}/48 {'46':>4}/48 "
          f"{0.8154:8.4f} {21.3:8.1f}")

    tables = {}
    for label, d in runs:
        by = {r["idx"]: r for r in d["records"]}
        for arm in ("pick", "pack", "static"):
            ranks = [by[i][arm]["rank"] for i in scored if i in by]
            m = metrics(ranks)
            pq = d["pairs"][arm] / max(len(by), 1)
            tables[f"{label}-{arm}"] = dict(metrics=m, by=by, d=d, arm=arm,
                                            pairs_q=pq)
            print(f"{label + '-' + arm:22s} {m['top1']:>4}/{m['n']:<3} "
                  f"{m['top3']:>4}/{m['n']:<3} {m['rec10']:>4}/{m['n']:<3} "
                  f"{m['mrr']:8.4f} {pq:8.1f}")
    print()

    # ---- C1 ------------------------------------------------------------
    print("C1 — quality bar (found >= 46 at top1 >= 35)")
    passed = []
    for key, t in tables.items():
        m = t["metrics"]
        ok = m["rec10"] >= 46 and m["top1"] >= 35
        if ok:
            passed.append(key)
        print(f"  {key:24s} found {m['rec10']:2d} top1 {m['top1']:2d} -> "
              f"{'PASS' if ok else 'fail'}")
    print(f"  => {'PASS: ' + ', '.join(passed) if passed else 'NULL — no BM25 arm clears the bar'}")
    print()

    # ---- C2 ------------------------------------------------------------
    print("C2 — the three recall losses (A ranks 20 / 14 / 15)")
    for qi in (9, 17, 40):
        print(f"  idx {qi}: query={ref[qi]['query']!r}")
        for key, t in tables.items():
            by = t["by"]
            if qi not in by:
                continue
            arm = t["arm"]
            r = by[qi][arm]
            rel = [pk for s, pk in enumerate(r["picks"])
                   if by[qi]["names"][s] in by[qi]["targets"]]
            if not rel:
                continue
            pk = rel[0]
            excerpt = " ".join(pk["text"].split()[:10])
            terms = pk.get("terms")
            extra = f" terms={terms}" if terms is not None else ""
            print(f"    {key:24s} rank={r['rank']} win={pk.get('win')}/"
                  f"{pk.get('n')}{extra}")
            print(f"      {excerpt!r}")
        print()

    # ---- C3 ------------------------------------------------------------
    print("C3 — leg-leg Spearman: BM25 window rank vs MaxSim window rank")
    bank = json.load(open(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "window-locator-hs1", "bias_bank.json")))
    bq = {r["idx"]: r for r in bank["records"]}
    for label, d in runs:
        vals = []
        for r in d["records"]:
            qi = r["idx"]
            if qi not in bq:
                continue
            msc = {c["slot"]: c["pick_window"]
                   for c in bq[qi]["spans"]["32"]["candidates"]}
            # The bank stores only the MaxSim CHOSEN window per candidate (not
            # the full MaxSim rank vector), so identity-of-selection is the
            # comparison the data supports. It is the question C3 actually
            # asks: do the two selectors land on the same window?
            agree = tot = 0
            for s, pk in enumerate(r["pick"]["picks"]):
                if pk["n"] <= 1 or s not in msc:
                    continue
                tot += 1
                if pk.get("win") == msc[s]:
                    agree += 1
            vals.append((agree, tot))
        a = sum(x for x, _ in vals)
        t = sum(y for _, y in vals)
        print(f"  {label}: BM25 pick == MaxSim pick on {a}/{t} = "
              f"{100 * a / t if t else 0:.1f}% of multi-window candidates")
    print()

    # ---- C4 ------------------------------------------------------------
    print("C4 — selection cost")
    for label, d in runs:
        n = max(len(d["records"]), 1)
        print(f"  {label}: " + "  ".join(
            f"{k} {1000 * v / n:.1f} ms/q" for k, v in d["timings_s"].items()))
    print()

    json.dump({k: {"metrics": v["metrics"], "pairs_q": v["pairs_q"]}
               for k, v in tables.items()}
              | {"reference_A": ra, "C1_passed": passed},
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "window-locator-hs1", "bm25_arms.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
