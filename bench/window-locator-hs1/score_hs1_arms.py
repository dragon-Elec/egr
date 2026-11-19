#!/usr/bin/env python3
"""Score the static-window -> hs1 arms, with the pre-registered criteria.

Criteria were written BEFORE the sweep (see REPORT.md, "Pre-registered"):

  PRIMARY  found@10 must recover >= 2 of idx 9 / 17 / 40 vs Arm A, AND
           top1 must not fall more than 1 below Arm A.
  SECONDARY top3 must not fall below Arm A's count.

Denominator note: the window-locator harness (`metrics.py`) scores only queries
whose expected file is in the candidate union, and reports the rest separately
so a candidate-recall miss is never silently dropped from the denominator and
never counted as a win. This script prints BOTH denominators.
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def summarize(recs, key):
    """metrics.py's definition over one arm; `None` = candidate-set miss."""
    scored = [r for r in recs if r.get(key) is not None]
    n = len(scored)
    if not n:
        return dict(n=0, n_total=len(recs), top1=0, top3=0, rec10=0, mrr=0.0)
    return dict(
        n=n,
        n_total=len(recs),
        top1=sum(1 for r in scored if r[key] == 1),
        top3=sum(1 for r in scored if r[key] <= 3),
        rec10=sum(1 for r in scored if r[key] <= 10),
        mrr=sum(1.0 / r[key] for r in scored) / n,
    )


def main():
    d = json.load(open(sys.argv[1]))
    recs = d["records"]
    arms = ["rank_A", "rank_B110", "rank_B220", "rank_C110", "rank_C220"]
    labels = {
        "rank_A": "A  top-110 slice",
        "rank_B110": "B110 potion 4x110w",
        "rank_B220": "B220 potion 3x220w",
        "rank_C110": "C110 ORACLE 110w",
        "rank_C220": "C220 ORACLE 220w",
    }
    print(f"artifact: {d['artifact']}")
    print(f"pools:    {d['pools']}")
    print(f"windows:  110w @ {d['windows']['110']}   220w @ {d['windows']['220']}")
    print(f"pairs scored: {d['n_pairs']}  max pair tokens: {d['max_pair_tokens']} (ceiling 8192)")
    print()
    print(f"{'arm':22s} {'n':>4} {'top1':>9} {'top3':>9} {'found@10':>9} {'MRR':>7}")
    for k in arms:
        m = summarize(recs, k)
        print(f"{labels[k]:22s} {m['n']:4d} {m['top1']:>4}/{m['n']:<4} "
              f"{m['top3']:>4}/{m['n']:<4} {m['rec10']:>4}/{m['n']:<4} {m['mrr']:7.4f}")
    print()

    # candidate-set misses named, never hidden
    miss = [r["idx"] for r in recs if r.get("rank_A") is None]
    print(f"candidate-set misses (not scored in any arm): {miss}")
    print()

    # ---- per-lost-query fate -------------------------------------------
    print("THE THREE RECALL LOSSES (rank per arm; rel chunk word counts):")
    for i in (9, 17, 40):
        r = next(x for x in recs if x["idx"] == i)
        fate = "  ".join(f"{lbl}={r.get(k)}" for k, lbl in
                         [("rank_A", "A"), ("rank_B110", "B110"), ("rank_B220", "B220"),
                          ("rank_C110", "C110"), ("rank_C220", "C220")])
        print(f"  idx {i:>2} {r['targets']} words={r['rel_word_counts']}")
        print(f"         {fate}")
        for tag in ("110", "220"):
            ws = r.get(f"rel_window_{tag}")
            if ws:
                print(f"         picked_{tag}: {ws}")
    print()

    # ---- criteria ------------------------------------------------------
    # "RECOVERED" = the document was OUTSIDE the top 10 under Arm A and is
    # INSIDE the top 10 under this arm. That is the honest translation of the
    # earlier sweeps' rank 0, which was measured at --k 10: a rank of 15 at
    # k=200 IS the rank-0 those tables recorded. Testing `rank_A is None`
    # instead would count only candidate-set misses and report 0 for a
    # genuine recovery — the bug this line used to have.
    a = summarize(recs, "rank_A")

    def in10(r, k):
        v = r.get(k)
        return v is not None and v <= 10

    recovered = {}
    for k in ("rank_B110", "rank_B220"):
        hits, who = 0, []
        for i in (9, 17, 40):
            r = next(x for x in recs if x["idx"] == i)
            if not in10(r, "rank_A") and in10(r, k):
                hits += 1
                who.append(i)
        recovered[k] = hits
        print(f"  {labels[k]}: recovered idx {who} from outside-top-10 "
              f"(A had {[next(x for x in recs if x['idx']==i).get('rank_A') for i in (9,17,40)]})")

    print("PRE-REGISTERED CRITERIA")
    for k in ("rank_B110", "rank_B220"):
        m = summarize(recs, k)
        prim = recovered[k] >= 2 and (m["top1"] >= a["top1"] - 1)
        sec = m["top3"] >= a["top3"]
        print(f"  {labels[k]}")
        print(f"    PRIMARY  recovered {recovered[k]}/3 (need >=2), "
              f"top1 {m['top1']} vs A {a['top1']} (may lose <=1)  -> "
              f"{'PASS' if prim else 'FAIL'}")
        print(f"    SECONDARY top3 {m['top3']} vs A {a['top3']} (must not fall) -> "
              f"{'PASS' if sec else 'FAIL'}")
        print(f"    VERDICT  {'CLEARS' if (prim and sec) else 'DOES NOT CLEAR'}")
    print()

    # ---- oracle headroom -------------------------------------------------
    for tag in ("110", "220"):
        c = summarize(recs, f"rank_C{tag}")
        b = summarize(recs, f"rank_B{tag}")
        print(f"headroom {tag}w: oracle rec10={c['rec10']} vs potion-picked={b['rec10']} "
              f"vs A={a['rec10']}; oracle top1={c['top1']} vs A={a['top1']}")
        if c["rec10"] <= a["rec10"] and c["top1"] <= a["top1"]:
            print(f"  -> the ORACLE itself does not beat A at {tag}w: windowing is not the lever")
    print()

    # ---- structural headroom: how many queries could windowing touch? ----
    touch = [r["idx"] for r in recs
             if any(w > 110 for w in r["rel_word_counts"])]
    print(f"queries whose RELEVANT chunk exceeds 110 words (windowing can act at all): "
          f"{len(touch)}/50 -> {touch}")
    touch220 = [r["idx"] for r in recs
                if any(w > 220 for w in r["rel_word_counts"])]
    print(f"...and exceeds 220 words (a 220w window can still truncate): "
          f"{len(touch220)}/50 -> {touch220}")


if __name__ == "__main__":
    main()
