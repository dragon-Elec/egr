#!/usr/bin/env python3
"""Score the D arms against the committed reference arms.

Reference arms are LOADED, never re-run:
  bench/window-locator-hs1/arms.json -> rank_A, rank_B110, rank_C110

Pre-registered criteria are printed first, with their verdicts computed from
the data — the text of the criteria lives in REPORT.md and was written before
the sweep.

Denominator: 48. idx 18 and idx 19 have no expected document in the candidate
union (a candidate-recall miss), and `metrics.py`'s convention excludes them
from every arm rather than scoring them as failures. The count is printed so
the denominator is never silently shifted.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def arm_metrics(recs, key):
    scored = [r for r in recs if r.get(key) is not None]
    n = len(scored)
    if not n:
        return dict(n=0, top1=0, top3=0, rec10=0, mrr=0.0)
    return dict(
        n=n,
        top1=sum(1 for r in scored if r[key] == 1),
        top3=sum(1 for r in scored if r[key] <= 3),
        rec10=sum(1 for r in scored if r[key] <= 10),
        mrr=sum(1.0 / r[key] for r in scored) / n,
    )


def in10(r, k):
    v = r.get(k)
    return v is not None and v <= 10


def main():
    dref = json.load(open(sys.argv[1]))     # bench/window-locator-hs1/arms.json
    dnew = json.load(open(sys.argv[2]))     # d_arms.json
    ref = {r["idx"]: r for r in dref["records"]}
    new = {r["idx"]: r for r in dnew["records"]}
    idxs = sorted(set(new) & set(ref))
    arms_new = dnew["arms"]

    print(f"artifact: {dnew['artifact']}")
    print(f"reference arms from: {sys.argv[1]}")
    print(f"max chunk tokens: {dnew['max_chunk_tokens']} (proves no baked 512 cap)")
    print(f"max hs1 pair tokens: {dnew['max_pair_tokens']} (ceiling 8192)")
    print(f"hs1 pairs scored: {dnew['n_pairs']}")
    print()

    table = [("A", "rank_A", ref), ("B110-mean", "rank_B110", ref),
             ("C110-oracle", "rank_C110", ref)]
    rows = []
    for lbl, key, src in table:
        m = arm_metrics([src[i] for i in idxs], key)
        rows.append((lbl, m))
    for arm in arms_new:
        m = arm_metrics([new[i] for i in idxs], f"rank_{arm}")
        rows.append((arm, m))

    print(f"{'arm':16s} {'n':>3} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8}")
    for lbl, m in rows:
        print(f"{lbl:16s} {m['n']:3d} {m['top1']:>3}/{m['n']:<4} "
              f"{m['top3']:>3}/{m['n']:<4} {m['rec10']:>3}/{m['n']:<4} {m['mrr']:8.4f}")
    print()

    a = arm_metrics([ref[i] for i in idxs], "rank_A")
    b = arm_metrics([ref[i] for i in idxs], "rank_B110")
    c = arm_metrics([ref[i] for i in idxs], "rank_C110")

    # ---- criterion 1: beat B110 on found@10, MRR not below A, and the pair --
    print("PRE-REGISTERED CRITERIA")
    for arm in arms_new:
        m = arm_metrics([new[i] for i in idxs], f"rank_{arm}")
        idx40 = new[40]
        idx42 = new[42]
        holds = (in10(idx40, f"rank_{arm}") and in10(idx42, f"rank_{arm}"))
        c1 = m["rec10"] > b["rec10"] and m["mrr"] >= a["mrr"]
        c2 = (c["rec10"] - m["rec10"]) <= 1
        print(f"  {arm}")
        print(f"    found@10 {m['rec10']} vs B110-mean {b['rec10']}  "
              f"MRR {m['mrr']:.4f} vs A {a['mrr']:.4f}")
        print(f"    idx40 rank={idx40.get(f'rank_{arm}')}  "
              f"idx42 rank={idx42.get(f'rank_{arm}')}  both-in-top10={holds}")
        print(f"    C1 (beat B110 found@10 AND MRR>=A AND hold idx40+idx42): "
              f"{'PASS' if (c1 and holds) else 'FAIL'}")
        print(f"    C2 (within 1 of oracle found@10 {c['rec10']}): "
              f"{'PASS' if c2 else 'FAIL'}")
        print(f"    oracle gap: found@10 {c['rec10']-m['rec10']:+d}, "
              f"top1 {c['top1']-m['top1']:+d}, MRR {c['mrr']-m['mrr']:+.4f}")
    print()

    # ---- idx 40 / 42 in full -------------------------------------------
    for i in (40, 42):
        r = new[i]
        print(f"idx {i}: {r['query']!r} targets={r['targets']} "
              f"rel_words={r['rel_word_counts']}")
        for lbl, key, src in table:
            print(f"   {lbl:12s} rank={src[i].get(key)}")
        for arm in arms_new:
            print(f"   {arm:12s} rank={r.get(f'rank_{arm}')} "
                  f"logit={r.get(f'rel_logit_{arm}')}")
            for pk in r.get(f"picked_{arm}", []):
                print(f"       picked window {pk['window']} "
                      f"(offset {pk['word_offset']} words, {pk['words']}w of "
                      f"{pk['n_windows']} windows) loc_score={pk['loc_score']:.4f}")
        print()

    # ---- per-query diff vs A --------------------------------------------
    print("PER-QUERY DIFF vs A (D110-maxsim if present, else first D arm)")
    focus = "D110-maxsim" if "D110-maxsim" in arms_new else arms_new[0]
    improved, worsened, same = [], [], 0
    for i in idxs:
        ra, rb = ref[i].get("rank_A"), new[i].get(f"rank_{focus}")
        if ra is None or rb is None:
            continue
        if rb < ra:
            improved.append((i, ra, rb))
        elif rb > ra:
            worsened.append((i, ra, rb))
        else:
            same += 1
    print(f"  {focus}: improved {len(improved)}, worsened {len(worsened)}, identical {same}")
    for i, ra, rb in improved:
        print(f"    + idx {i:>2}: {ra} -> {rb}  {new[i]['query'][:52]}")
    for i, ra, rb in worsened:
        print(f"    - idx {i:>2}: {ra} -> {rb}  {new[i]['query'][:52]}")
    print()

    # ---- tail metrics: the picker's whole job --------------------------
    print("WHERE THE PICKER CAN ACT (relevant chunk has >1 window at 110w)")
    act = [i for i in idxs
           if new[i].get("n_multi_window_110", 0) > 0
           or any(w > 110 for w in new[i]["rel_word_counts"])]
    print(f"  {len(act)}/48 queries: {act}")
    if act:
        for arm in ["rank_A", "rank_B110", "rank_C110"] + [f"rank_{x}" for x in arms_new]:
            m = arm_metrics([ref[i] if arm in ("rank_A", "rank_B110", "rank_C110") else new[i]
                             for i in act], arm)
            print(f"    {arm.replace('rank_',''):14s} found@10 {m['rec10']}/{m['n']} "
                  f"top1 {m['top1']}/{m['n']} MRR {m['mrr']:.4f}")
    print()
    print("timings (s):", {k: round(v, 2) for k, v in dnew["timings_s"].items()})


if __name__ == "__main__":
    main()
