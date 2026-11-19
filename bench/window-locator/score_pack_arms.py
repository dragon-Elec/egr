#!/usr/bin/env python3
"""Score the packing arms against the pre-registered gate.

Reports per arm/grid: found@10, top3, top1, MRR, pairs/query, max pair tokens,
and — because the prereg said the corpus might make this vacuous — the packing
BREAKDOWN: how many candidates actually compressed, how many kept the whole
chunk, and the distribution of spans.
"""
import json
import os
import statistics as st
import sys


def metrics(ranks):
    v = [r for r in ranks if r is not None]
    n = len(v)
    if not n:
        return dict(n=0, top1=0, top3=0, rec10=0, mrr=0.0)
    return dict(n=n, top1=sum(1 for x in v if x == 1),
                top3=sum(1 for x in v if x <= 3),
                rec10=sum(1 for x in v if x <= 10),
                mrr=sum(1.0 / x for x in v) / n)


def main():
    pack = json.load(open(sys.argv[1]))
    ref = {r["idx"]: r for r in json.load(open(sys.argv[2]))["records"]}
    scored = sorted(i for i, r in ref.items() if r.get("rank_A") is not None)
    recs = {r["idx"]: r for r in pack["records"] if r["idx"] in scored}

    print(f"artifact: {pack['artifact']}")
    print(f"budget: {pack['budget']} tokens | separator {pack['separator']!r}")
    print(f"queries scored: {len(recs)} of {len(pack['records'])}")
    print(f"max pair tokens: {pack['max_pair_tokens']} (must be < 2048)")
    print()

    a = metrics([ref[i]["rank_A"] for i in scored])
    print(f"{'arm':10s} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8} {'pairs/q':>8}")
    print(f"{'A (shipped)':10s} {a['top1']:>4}/{a['n']:<3} {a['top3']:>4}/{a['n']:<3} "
          f"{a['rec10']:>4}/{a['n']:<3} {a['mrr']:8.4f} {'21.3':>8}")

    arms = sorted({k for r in recs.values() for k in r["arms"]})
    table = {}
    for k in arms:
        ranks = [recs[i]["arms"][k]["rank"] for i in scored]
        m = metrics(ranks)
        pq = pack["pairs"][k] / len(recs)
        table[k] = dict(metrics=m, pairs_q=pq)
        print(f"{k:10s} {m['top1']:>4}/{m['n']:<3} {m['top3']:>4}/{m['n']:<3} "
              f"{m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} {pq:8.1f}")
    print()

    # ---- packing breakdown: did anything actually compress? -------------
    print("PACKING BREAKDOWN (did the budget bind?)")
    for k in arms:
        compressed = whole = short = 0
        spans_hist = []
        kept = []
        for r in recs.values():
            for mm in r["arms"][k]["meta"]:
                if mm["short"]:
                    short += 1
                    continue
                spans_hist.append(mm["spans"])
                kept.append(mm["kept_tokens"])
                if mm["spans"] == 1 and mm["windows"] == mm.get("n_windows"):
                    whole += 1
                else:
                    compressed += 1
        print(f"  {k}: {short} short (shipped slice), {whole} kept the WHOLE chunk, "
              f"{compressed} actually compressed")
        if kept:
            print(f"       kept tokens: median {st.median(kept):.0f} "
                  f"max {max(kept)} | spans: median {st.median(spans_hist):.0f} "
                  f"max {max(spans_hist)}")
    print()

    # ---- the pre-registered gate ---------------------------------------
    print("PRE-REGISTERED GATE: found@10 >= 46 AND top1 >= 36 AND MRR >= .8133")
    passed = []
    for k in arms:
        m = table[k]["metrics"]
        c1 = m["rec10"] >= 46
        c2 = m["top1"] >= 36
        c3 = m["mrr"] >= 0.8133
        ok = c1 and c2 and c3
        if ok:
            passed.append(k)
        print(f"  {k:10s} found {m['rec10']:2d}{'Y' if c1 else 'n'} "
              f"top1 {m['top1']:2d}{'Y' if c2 else 'n'} "
              f"MRR {m['mrr']:.4f}{'Y' if c3 else 'n'} -> {'PASS' if ok else 'FAIL'}")
    print(f"  => {'PASS: ' + ', '.join(passed) if passed else 'NULL — no packing arm clears the gate'}")
    print()

    # ---- per-query movement vs A ---------------------------------------
    for k in arms:
        moved = []
        for i in scored:
            ra, rk = ref[i]["rank_A"], recs[i]["arms"][k]["rank"]
            if ra != rk:
                moved.append((i, ra, rk))
        print(f"  {k}: {len(moved)} queries moved vs A")
        for mv in moved[:8]:
            print(f"      idx {mv[0]:>2}: {mv[1]} -> {mv[2]}")

    json.dump({"artifact": pack["artifact"], "budget": pack["budget"],
               "separator": pack["separator"], "max_pair_tokens": pack["max_pair_tokens"],
               "reference_A": a,
               "arms": {k: dict(table[k],
                                moved=len([1 for i in scored
                                           if ref[i]["rank_A"] != recs[i]["arms"][k]["rank"]]))
                        for k in arms},
               "gate_passed": passed},
              open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
