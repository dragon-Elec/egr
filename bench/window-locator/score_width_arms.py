#!/usr/bin/env python3
"""Score the width arms against the pre-registered criteria.

S110 is arm A, loaded from `arms.json` — never re-run.

Criteria (written in REPORT_WIDTH.md BEFORE the sweep):
  C1  does any plain wider slice (S150..S400) beat A on found@10 WITHOUT
      losing top1?
  C2  if not, a conditional arm must reach found@10 >= 46 and top3 >= 41.
  C3  latency: median per-query hs1 pairs must stay <= 1.5x arm A's, which is
      the shipped cost (one pair per candidate, i.e. `n_union`).

Cost is reported as PAIRS, not milliseconds, for the same reason every other
report in this directory does: milliseconds here are a Python/ORT-1.27 replica,
while the pair count is what the shipped Rust path would actually pay.
"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def metrics(recs, key):
    v = [r.get(key) for r in recs if r.get(key) is not None]
    n = len(v)
    if not n:
        return dict(n=0, top1=0, top3=0, rec10=0, mrr=0.0)
    return dict(n=n,
                top1=sum(1 for x in v if x == 1),
                top3=sum(1 for x in v if x <= 3),
                rec10=sum(1 for x in v if x <= 10),
                mrr=sum(1.0 / x for x in v) / n)


def main():
    ref = {r["idx"]: r for r in json.load(open(sys.argv[1]))["records"]}
    d = json.load(open(sys.argv[2]))
    recs = [r for r in d["records"] if r["idx"] in ref]
    idxs = sorted(r["idx"] for r in recs)
    arms = d["arms"]

    print(f"artifact: {d['artifact']}")
    print(f"word floor: {d['word_floor']} words never windowed")
    print(f"chunk tokens: max {d['max_chunk_tokens']}, n==512 {d['n_tokens_512']}")
    print(f"hs1 max pair tokens: {d['max_pair_tokens']} (ceiling 8192)")
    print(f"hs1 pairs total: {d['n_pairs']}")
    print()

    a = metrics([ref[i] for i in idxs], "rank_A")
    base_pairs = st.median([r["n_union"] for r in recs])

    print(f"{'arm':10s} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8} "
          f"{'pairs/q':>8} {'x A':>6}")
    m = metrics([ref[i] for i in idxs], "rank_A")
    print(f"{'S110 (A)':10s} {m['top1']:>4}/{m['n']:<3} {m['top3']:>4}/{m['n']:<3} "
          f"{m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} {base_pairs:8.0f} {1.0:6.2f}")
    results = {}
    for arm in arms:
        m = metrics(recs, f"rank_{arm}")
        pq = st.median([r[f"pairs_{arm}"] for r in recs])
        results[arm] = (m, pq)
        print(f"{arm:10s} {m['top1']:>4}/{m['n']:<3} {m['top3']:>4}/{m['n']:<3} "
              f"{m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} {pq:8.0f} {pq/base_pairs:6.2f}")
    print()

    # ---- criteria -------------------------------------------------------
    print("PRE-REGISTERED CRITERIA")
    winners = []
    for arm in arms:
        if not arm.startswith("S"):
            continue
        m, _ = results[arm]
        ok = m["rec10"] > a["rec10"] and m["top1"] >= a["top1"]
        if ok:
            winners.append(arm)
        print(f"  C1 {arm}: found@10 {m['rec10']} vs A {a['rec10']}, "
              f"top1 {m['top1']} vs A {a['top1']} -> "
              f"{'PASS' if ok else 'FAIL'}")
    print(f"  C1 VERDICT: {'PASS — ' + ', '.join(winners) if winners else 'FAIL (no plain width wins)'}")
    print()
    for arm in arms:
        if arm.startswith("S"):
            continue
        m, pq = results[arm]
        c2 = m["rec10"] >= 46 and m["top3"] >= 41
        c3 = pq <= 1.5 * base_pairs
        print(f"  C2 {arm}: found@10 {m['rec10']} (need >=46), top3 {m['top3']} "
              f"(need >=41) -> {'PASS' if c2 else 'FAIL'}")
        print(f"  C3 {arm}: {pq:.0f} pairs/q vs {base_pairs:.0f} shipped "
              f"= {pq/base_pairs:.2f}x (need <=1.5x) -> {'PASS' if c3 else 'FAIL'}")
    print()

    # ---- the three diagnostic queries -----------------------------------
    print("THE THREE DIAGNOSTIC QUERIES (dilution: idx40/42; shredding: idx13)")
    for i in (40, 42, 13):
        r = next(x for x in recs if x["idx"] == i)
        print(f"  idx {i}: rel words={r['rel_word_counts']} tokens={r['rel_tokens']}")
        print(f"    A/S110={ref[i].get('rank_A')}  " + "  ".join(
            f"{arm}={r.get(f'rank_{arm}')}" for arm in arms))
        for arm in arms:
            pl = r.get(f"plan_{arm}")
            if pl:
                print(f"      {arm}: {pl}")
        print()

    # ---- how many chunks each arm actually windowed ---------------------
    print("WINDOWING ACTIVITY (how many chunks needed >1 pair, per arm)")
    for arm in arms:
        if arm.startswith("S"):
            continue
        plans = [pk for r in recs for pk in r.get(f"plan_{arm}", [])]
        wd = [p for p in plans if p.get("windowed")]
        print(f"  {arm}: {len(wd)}/{len(plans)} relevant chunks windowed, "
              f"median windows {st.median([p['n'] for p in wd]) if wd else 0:.0f}")
    print()
    print("timings (s):", {k: round(v, 1) for k, v in d["timings_s"].items()})


if __name__ == "__main__":
    main()
