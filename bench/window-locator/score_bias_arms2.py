#!/usr/bin/env python3
"""Score the corrected arms from the window bank. No inference.

Arms, all on the same 50 queries / same pools / same hs1 outputs:

  max32 / max64        — plain window-max (the biased baseline, reproduced here
                         to prove the bank agrees with the earlier lane)
  bucket32 / bucket64  — bucket-normalized max
  topk32 / topk64      — mean of the 3 best windows
  distinct32 / 64      — max - median(window scores)
  pick32 / pick64      — the MaxSim locator chooses ONE window per candidate.
                         This is structurally N=1: `corr(score, N)` is zero by
                         construction, and the cost is exactly `n_union` pairs,
                         i.e. the SHIPPED cost. Included because the locator and
                         the width had never been combined with a correction.
  floor-*              — corrections applied only to genuinely windowed chunks;
                         N==1 candidates keep their own whole-chunk logit, which
                         is what the shipped path gives them.

`pick` arms are the key comparison: they are the only design where the length
bias cannot exist as a statistic, because the statistic never sees N.
"""
import json
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bias_correct as bc


def metrics(ranks):
    v = [r for r in ranks if r is not None]
    n = len(v)
    if not n:
        return dict(n=0, top1=0, top3=0, rec10=0, mrr=0.0)
    return dict(n=n,
                top1=sum(1 for x in v if x == 1),
                top3=sum(1 for x in v if x <= 3),
                rec10=sum(1 for x in v if x <= 10),
                mrr=sum(1.0 / x for x in v) / n)


def rank_of(slots, names, targets):
    order = sorted(slots.items(), key=lambda kv: -kv[1])
    for pos, (slot, _) in enumerate(order, 1):
        if names[slot] in targets:
            return pos
    return None


def main():
    bank = json.load(open(sys.argv[1]))
    ref = {r["idx"]: r for r in json.load(open(sys.argv[2]))["records"]}
    scored = {i for i, r in ref.items() if r.get("rank_A") is not None}
    recs = [r for r in bank["records"] if r["idx"] in scored]

    print(f"artifact: {bank['artifact']}")
    print(f"queries scored: {len(recs)} of {len(bank['records'])}"
          f" ({len(bank['records']) - len(recs)} candidate-set misses excluded)")
    print(f"max pair tokens: {bank['max_pair_tokens']} (ceiling 8192)")
    print(f"chunk tokens: max {bank['max_chunk_tokens']}, n==512 {bank['n_tokens_512']}")
    print(f"word floor: {bank['word_floor']} words")
    print()

    # ---- bucket fit, per span, from this bank --------------------------
    fits = {}
    for span in bank["spans"]:
        rows = [(r["idx"], s, c["logits"])
                for r in recs for s, c in enumerate(r["spans"][str(span)]["candidates"])]
        fits[str(span)] = bc.fit_buckets(rows, bc.BUCKET_EDGES)
        stats, groups = fits[str(span)]
        print(f"N buckets at {span}tok (merged to >= {bc.MIN_BUCKET} samples):")
        for lo_b, hi_b in groups:
            lo = bc.bucket_lo_hi(lo_b)[0]
            hi = bc.bucket_lo_hi(hi_b)[1]
            n = sum(1 for _, _, v in rows if lo_b <= bc.bucket_of(len(v)) <= hi_b)
            m, s = stats[(lo_b, hi_b)]
            print(f"   N {lo}-{hi if hi < 10**9 else '+'}: n={n:4d} "
                  f"mean={m:+.3f} std={s:.3f}")
        print()

    # ---- arms -----------------------------------------------------------
    arm_ranks, arm_pairs, arm_corr = {}, {}, {}

    for span in bank["spans"]:
        stats, _ = fits[str(span)]
        for kind in ("max", "bucket", "topk", "distinct", "pick", "floor-bucket",
                     "floor-topk"):
            ranks, pairs = [], []
            pairs_total = 0
            score_pairs = []
            for r in recs:
                cands = r["spans"][str(span)]["candidates"]
                slots = {}
                for s, c in enumerate(cands):
                    v = c["logits"]
                    pairs_total += len(v)
                    if kind == "pick":
                        # ONE pair per candidate — the locator's choice.
                        slots[s] = float(c["pick_logit"])
                        score_pairs.append((float(c["pick_logit"]), 1))
                        continue
                    k = kind.replace("floor-", "")
                    val = bc.correct(v, k, stats)
                    if kind.startswith("floor-") and len(v) == 1:
                        val = float(v[0])
                    slots[s] = val
                    score_pairs.append((val, len(v)))
                ranks.append(rank_of(slots, r["names"], r["targets"]))
                # COST differs by design and the table must say so:
                #   * a corrected-window arm judges EVERY window  -> sum(len(v))
                #   * a pick arm judges ONE window per candidate   -> len(cands)
                # Counting candidates for both would make the 7x arm look free.
                pairs.append(len(cands) if kind == "pick"
                             else sum(len(c["logits"]) for c in cands))
            key = f"{kind.replace('floor-', 'floor-')}{span}"
            arm_ranks[key] = ranks
            arm_pairs[key] = (st.median(pairs), pairs_total)
            arm_corr[key] = bc.corr_with_n(score_pairs) if kind != "pick" else (0.0, 0.0)

    # pick arms cost one pair per candidate, so their "pairs_total" above counted
    # ALL windows; correct that: a pick arm pays `n_union` per query.
    for span in bank["spans"]:
        key = f"pick{span}"
        arm_pairs[key] = (st.median([len(r["names"]) for r in recs]),
                          sum(len(r["names"]) for r in recs))

    ra = metrics([ref[i]["rank_A"] for i in sorted(scored)])
    base_pairs = st.median([len(r["names"]) for r in recs])

    print(f"{'arm':16s} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8} "
          f"{'pairs/q':>8} {'x ship':>7} {'corr(score,N)':>15}")
    print(f"{'A (S110)':16s} {ra['top1']:>4}/{ra['n']:<3} {ra['top3']:>4}/{ra['n']:<3} "
          f"{ra['rec10']:>4}/{ra['n']:<3} {ra['mrr']:8.4f} {base_pairs:8.0f} "
          f"{1.0:7.2f} {'—':>15}")
    order = [f"{k}{s}" for s in bank["spans"]
             for k in ("max", "bucket", "topk", "distinct", "pick", "floor-bucket",
                       "floor-topk")]
    for key in order:
        m = metrics(arm_ranks[key])
        pq, _ = arm_pairs[key]
        p, sp = arm_corr[key]
        print(f"{key:16s} {m['top1']:>4}/{m['n']:<3} {m['top3']:>4}/{m['n']:<3} "
              f"{m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} {pq:8.0f} "
              f"{pq/base_pairs:7.2f} {p:+7.3f}/{sp:+6.3f}")
    print()

    # ---- criterion verdicts --------------------------------------------
    print("PRE-REGISTERED CRITERION 1: found@10 >= 46 AND top3 >= 41 AND |corr| < 0.15")
    ok = []
    for key in order:
        m = metrics(arm_ranks[key])
        p, _ = arm_corr[key]
        pq, _ = arm_pairs[key]
        c1 = m["rec10"] >= 46 and m["top3"] >= 41 and abs(p) < 0.15
        c2 = pq <= 1.5 * base_pairs
        flag = []
        if c1:
            flag.append("C1 PASS")
            ok.append(key)
        if c2:
            flag.append("C2 PASS (<=1.5x)")
        print(f"  {key:16s} found={m['rec10']:2d} top3={m['top3']:2d} "
              f"|corr|={abs(p):.3f}  {pq/base_pairs:.2f}x  {'  '.join(flag) or 'fail'}")
    print()
    print(f"CRITERION 1 passes for: {ok or 'NONE'}")

    json.dump({"artifact": bank["artifact"],
               "arms": {k: {"metrics": metrics(v),
                            "pearson": arm_corr[k][0],
                            "spearman": arm_corr[k][1],
                            "pairs_median": arm_pairs[k][0],
                            "pairs_total": arm_pairs[k][1]} for k, v in arm_ranks.items()},
               "reference_A": ra,
               "buckets": {k: [{"lo": bc.bucket_lo_hi(lo_b)[0],
                                "hi": bc.bucket_lo_hi(hi_b)[1],
                                "mean": fits[k][0][(lo_b, hi_b)][0],
                                "std": fits[k][0][(lo_b, hi_b)][1]}
                               for lo_b, hi_b in fits[k][1]]
                           for k in fits},
               "n_queries": len(recs)},
              open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
