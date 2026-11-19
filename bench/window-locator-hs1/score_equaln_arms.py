#!/usr/bin/env python3
"""Equal-N arbitration arms, the RRF falsification, and the judge-as-locator test.

NO INFERENCE. Every logit this file needs is already banked in
`blend_bank.json` (head slice, MaxSim located window + confidence, all window
logits). The lane's whole cost is therefore O(JSON), which is why it runs at
all on this box.

Arms
  A      head slice only (1 draw)                       — the shipped unit
  pick32 MaxSim picks ONE window (1 draw)               —Report_BIAS winner
  E2     max(head, maxsim_located) for every candidate  — 2 nominal draws
  E2s    same, second draw only when maxsim_conf > 0.20 — gated
  RRF    RRF k=60 over head rank and MaxSim score rank

THE MEASUREMENT TRAP THIS FILE GUARDS AGAINST, recorded in PREREG_EQUALN.md:
on the 579 candidates whose chunk fits one window, `maxsim_logit == head_logit`
exactly, so the second draw is a no-op and `max()` reduces to head. Nominal N is
2 for everyone; EFFECTIVE N is 2 only for the 442 windowed candidates. Both
correlations are printed so a fair-looking 0.000 cannot stand in for fairness.
"""
import json
import os
import statistics as st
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


def order(scores):
    return sorted(scores.items(), key=lambda kv: -kv[1])


def rank_in(scores, names, targets):
    for pos, (slot, _) in enumerate(order(scores), 1):
        if names[slot] in targets:
            return pos
    return None


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def rrf(rank_a, rank_b, k=60):
    """RRF over two rank dicts {slot: rank}. Missing => worst rank + 1."""
    slots = set(rank_a) | set(rank_b)
    worst = max(list(rank_a.values()) + list(rank_b.values())) + 1
    return {s: 1.0 / (k + rank_a.get(s, worst)) + 1.0 / (k + rank_b.get(s, worst))
            for s in slots}


def main():
    bank = json.load(open(sys.argv[1]))
    ref = {r["idx"]: r for r in json.load(open(sys.argv[2]))["records"]}
    scored = sorted(i for i, r in ref.items() if r.get("rank_A") is not None)
    recs = {r["idx"]: r for r in bank["records"] if r["idx"] in scored}

    n_cand = sum(len(r["candidates"]) for r in recs.values())
    print(f"artifact: {bank['artifact']}")
    print(f"{n_cand} candidates over {len(scored)} scored queries")
    print(f"max pair tokens banked: {bank['max_pair_tokens']} (ceiling 8192)\n")

    # ---------------- arm construction ---------------------------------
    ranks = {k: [] for k in ("A", "pick32", "E2", "E2s", "RRF", "head_only")}
    pairs = {k: 0 for k in ("A", "pick32", "E2", "E2s", "RRF")}
    pts_nom = {k: [] for k in ranks}     # (score, N_nominal)
    pts_eff = {k: [] for k in ranks}     # (score, N_effective)
    per_query_scores = {}                # for the idx-14 syndrome

    for qi in scored:
        r = recs[qi]
        heads, picks, e2, e2s, eff = {}, {}, {}, {}, {}
        for c in r["candidates"]:
            s = c["slot"]
            h = c["head_logit"]
            heads[s] = h
            picks[s] = c["maxsim_logit"] if (c["windowed"] and c["maxsim_pick"] != 0) else h
            e2[s] = max(h, c["maxsim_logit"])
            e2s[s] = (max(h, c["maxsim_logit"])
                      if (c["windowed"] and c["maxsim_pick"] != 0
                          and c["maxsim_conf"] > 0.20) else h)
            # effective draws: 2 only where the second text is a DISTINCT draw
            eff[s] = 2 if (c["windowed"] and c["maxsim_pick"] != 0) else 1
        pairs["A"] += len(heads)
        pairs["pick32"] += len(heads)
        pairs["E2"] += 2 * len(heads)
        pairs["E2s"] += sum(1 for c in r["candidates"]
                            if c["windowed"] and c["maxsim_pick"] != 0
                            and c["maxsim_conf"] > 0.20) + len(heads)
        # RRF fuses arm A's head ranks with the STATIC MaxSim score ranks: one
        # hs1 draw per candidate and zero extra judge calls. Reporting 0 here
        # would read as "free superpowers"; it is the same cost as A.
        pairs["RRF"] += len(heads)

        # RRF: head ranks vs MaxSim score ranks
        hrank = {s: i for i, (s, _) in enumerate(order(heads), 1)}
        mrank = {s: i for i, (s, _) in enumerate(order({k: v for k, v in
                 ((c["slot"], c["maxsim_logit"]) for c in r["candidates"])}), 1)}
        fused = rrf(hrank, mrank, 60)

        names, targets = r["names"], r["targets"]
        ranks["A"].append(rank_in(heads, names, targets))
        ranks["pick32"].append(rank_in(picks, names, targets))
        ranks["E2"].append(rank_in(e2, names, targets))
        ranks["E2s"].append(rank_in(e2s, names, targets))
        ranks["RRF"].append(rank_in(fused, names, targets))
        per_query_scores[qi] = {"heads": heads, "e2": e2, "e2s": e2s,
                                "eff": eff, "names": names, "targets": targets}

        for s, c in enumerate(r["candidates"]):
            pass
        for c in r["candidates"]:
            s = c["slot"]
            pts_nom["E2"].append((e2[s], 2))
            pts_eff["E2"].append((e2[s], eff[s]))
            pts_nom["E2s"].append((e2s[s], 2))
            pts_eff["E2s"].append((e2s[s], eff[s]))
            pts_nom["pick32"].append((picks[s], 2 if c["windowed"] else 1))
            pts_eff["pick32"].append((picks[s], eff[s]))
            pts_nom["A"].append((heads[s], 1))
            pts_eff["A"].append((heads[s], 1))

    # ---------------- the arm table ------------------------------------
    base = pairs["A"] / len(scored)
    print(f"{'arm':10s} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8} "
          f"{'pairs/q':>8} {'x ship':>7} {'corr(nom)':>10} {'corr(eff)':>10}")
    table = {}
    for k in ("A", "pick32", "E2", "E2s", "RRF"):
        m = metrics(ranks[k])
        pq = pairs[k] / len(scored)
        cn = pearson([a for a, _ in pts_nom[k]], [b for _, b in pts_nom[k]])
        ce = pearson([a for a, _ in pts_eff[k]], [b for _, b in pts_eff[k]])
        table[k] = dict(metrics=m, pairs_q=pq, corr_nominal=cn, corr_effective=ce)
        print(f"{k:10s} {m['top1']:>4}/{m['n']:<3} {m['top3']:>4}/{m['n']:<3} "
              f"{m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} {pq:8.1f} "
              f"{pq/base:7.2f} {cn:+10.3f} {ce:+10.3f}")
    print()

    # ---------------- criteria -----------------------------------------
    a, p32, e2, e2s, rr = (table[k]["metrics"] for k in ("A", "pick32", "E2", "E2s", "RRF"))
    print("CRITERIA")
    c1 = e2["rec10"] > p32["rec10"] and e2["top1"] >= p32["top1"]
    print(f"  C1 E2 vs pick32: found {e2['rec10']} vs {p32['rec10']}, "
          f"top1 {e2['top1']} vs {p32['top1']} -> {'PASS' if c1 else 'FAIL'}")
    c2 = not (e2["rec10"] <= a["rec10"] or e2["top1"] < a["top1"])
    print(f"  C2 E2 vs A:      found {e2['rec10']} vs {a['rec10']}, "
          f"top1 {e2['top1']} vs {a['top1']} -> {'PASS' if c2 else 'FAIL (equal-N fails outright)'}")
    c5 = table["E2"]["pairs_q"] <= 2.0 * base
    print(f"  C5 E2 pairs:     {table['E2']['pairs_q']:.1f}/q vs {2*base:.0f} budget "
          f"({table['E2']['pairs_q']/base:.2f}x) -> {'PASS' if c5 else 'FAIL'}")
    print(f"     E2s pairs:    {table['E2s']['pairs_q']:.1f}/q "
          f"({table['E2s']['pairs_q']/base:.2f}x)")
    print(f"  C4 RRF:          found {rr['rec10']} top1 {rr['top1']} MRR {rr['mrr']:.4f} "
          f"vs A {a['rec10']}/{a['top1']}/{a['mrr']:.4f} -> "
          f"{'LOST as predicted' if rr['rec10'] <= a['rec10'] else 'WON (contradicts prior)'}")
    print()

    # ---------------- C3: judge-as-locator -------------------------------
    # Every windowed candidate with TWO DISTINCT texts. "Answer-bearing" is
    # decided by whether the window text contains the query's expected-file
    # answer... which the bank does not store. The measurable proxy the corpus
    # DOES support: a window's own logit vs the head's, and whether the
    # winning text is the located window or the head slice.
    wins_located = wins_head = 0
    for qi in scored:
        r = recs[qi]
        for c in r["candidates"]:
            if not (c["windowed"] and c["maxsim_pick"] != 0):
                continue
            if c["maxsim_logit"] > c["head_logit"]:
                wins_located += 1
            elif c["maxsim_logit"] < c["head_logit"]:
                wins_head += 1
    tot = wins_located + wins_head
    print("C3 — JUDGE-AS-LOCATOR (within-chunk, two distinct texts)")
    print(f"  windowed candidates with a distinct second draw: {tot}")
    print(f"  located window outscored the head slice: {wins_located} "
          f"({100*wins_located/tot:.1f}%)")
    print(f"  head slice outscored the located window: {wins_head} "
          f"({100*wins_head/tot:.1f}%)")
    print()

    # ---------------- C6: idx-14 syndrome -------------------------------
    print("C6 — UNCHANGED CANDIDATES: did a rival's second draw move them?")
    moved = []
    for qi in scored:
        q = per_query_scores[qi]
        ra = rank_in(q["heads"], q["names"], q["targets"])
        re = rank_in(q["e2"], q["names"], q["targets"])
        if ra != re:
            moved.append((qi, ra, re, ref[qi]["query"][:44]))
    print(f"  queries whose relevant rank changed under E2: {len(moved)}")
    for m in moved:
        print(f"    idx {m[0]:>2}: {m[1]} -> {m[2]}   {m[3]}")
    print()

    json.dump({"artifact": bank["artifact"], "table": table,
               "judge_as_locator": {"distinct": tot, "located_wins": wins_located,
                                    "head_wins": wins_head,
                                    "located_frac": wins_located / tot if tot else 0.0},
               "c6_changed": moved,
               "criteria": {"C1": c1, "C2": c2, "C5": c5}},
              open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
