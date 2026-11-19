#!/usr/bin/env python3
"""Verify (or kill) the blend-max design against the pre-registered criteria.

    blend_score = max(head_slice_logit, located_window_logit)

Two pickers are evaluated, because only one of them can run in the shipped Rust
binary (see PREREG_BLEND.md):

  maxsim — static per-token MaxSim. Needs the embedding TABLE, which
           `src/quick/potion.rs` cannot reach (its graph exposes one pooled
           output). Python-only today.
  pmean  — potion MEAN-pooled cosine over candidate windows. This is `B110`'s
           picker and the ONLY one reachable from Rust without a new table
           loader.

Criteria (fixed in PREREG_BLEND.md before any number here was computed):
  C1  found@10 >= 46, top3 >= 41, top1 >= 36, MRR >= .8133
  C2  pairs/query <= 1.5 x shipped (25)
  C3  |corr(score, N)| < 0.20   [relaxed from 0.15 ON PURPOSE - see prereg]
  C4  blend_score >= head_score for ALL candidates (count must be 0)
  C5  threshold curve at 0.00 / 0.15 / 0.20 / 0.26 / 0.35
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
    return dict(n=n, top1=sum(1 for x in v if x == 1),
                top3=sum(1 for x in v if x <= 3),
                rec10=sum(1 for x in v if x <= 10),
                mrr=sum(1.0 / x for x in v) / n)


def rank_of(scores, names, targets):
    for pos, (slot, _) in enumerate(sorted(scores.items(), key=lambda kv: -kv[1]), 1):
        if names[slot] in targets:
            return pos
    return None


def build(records, kind, thr, head="slice", use_head=True):
    """head: "slice" = the shipped 110-word unit; "w0" = the first window.

    THE DISTINCTION IS THE FINDING. The orchestrator's table reproduces exactly
    with head="w0" and fails its own guarantee there: 101 of 1021 candidates
    then score BELOW what egr ships. head="slice" is monotone (0 violations) and
    fails C1 instead. `violations` below is measured against the SHIPPED score
    in both cases, which is the only comparison that means anything.
    """
    """All candidate scores for one (picker, threshold, blend|replace) config."""
    per_query = {}
    pairs = 0
    corr_pts = []
    mono_violations = []
    for r in records:
        sc = {}
        for c in r["candidates"]:
            base = c["head_logit"] if head == "slice" else c["win_logits"][0]
            if kind == "maxsim":
                win, conf = c["maxsim_logit"], c["maxsim_conf"]
            else:
                win, conf = c["pmean_logit"], c["pmean_conf"]
            extra = bool(c["windowed"]) and (
                kind != "maxsim" or c["maxsim_pick"] != 0) and conf > thr
            if extra:
                pairs += 2
                val = max(base, win) if use_head else win
            else:
                pairs += 1
                val = base
            # C4 is always checked against what egr SHIPS, never against the
            # arm's own floor -- that is what makes it a safety property.
            if val < c["head_logit"] - 1e-9:
                mono_violations.append((r["idx"], c["slot"],
                                        c["head_logit"], val))
            sc[c["slot"]] = val
            corr_pts.append((val, c["n_windows"]))
        per_query[r["idx"]] = sc
    return per_query, pairs / max(len(records), 1), corr_pts, mono_violations


def main():
    bank = json.load(open(sys.argv[1]))
    ref = {r["idx"]: r for r in json.load(open(sys.argv[2]))["records"]}
    scored = {i for i, r in ref.items() if r.get("rank_A") is not None}
    recs = [r for r in bank["records"] if r["idx"] in scored]
    byidx = {r["idx"]: r for r in recs}
    base = st.median([len(r["candidates"]) for r in recs])

    print(f"artifact: {bank['artifact']}")
    print(f"candidates: {sum(len(r['candidates']) for r in recs)} over {len(recs)} queries")
    print(f"shipped pairs/query (one slice per candidate): {base:.0f}")
    print(f"max pair tokens this bank: {bank['max_pair_tokens']} (ceiling 8192)")
    print()

    ra = metrics([ref[i]["rank_A"] for i in sorted(scored)])

    # ---- the orchestrator's numbers, reproduced -------------------------
    print("REPRODUCING THE ORCHESTRATOR'S TABLE")
    print(f"{'arm':30s} {'top1':>8} {'top3':>8} {'found@10':>9} {'MRR':>8} "
          f"{'pairs/q':>8} {'corr':>7}")
    print(f"{'A shipped S110':30s} {ra['top1']:>4}/{ra['n']:<3} {ra['top3']:>4}/{ra['n']:<3} "
          f"{ra['rec10']:>4}/{ra['n']:<3} {ra['mrr']:8.4f} {base:8.0f} {'—':>7}")

    rows = []
    for head in ("slice", "w0"):
      for kind in ("maxsim", "pmean"):
        for thr in (0.0, 0.15, 0.20, 0.26, 0.35):
            pq, ppq, pts, _ = build(recs, kind, thr, head=head)
            ranks = [rank_of(pq[i], byidx[i]["names"], byidx[i]["targets"]) for i in sorted(scored)]
            m = metrics(ranks)
            p, _s = bc.corr_with_n([(a, b) for a, b in pts])
            rows.append((head, kind, thr, m, ppq, p, ranks))
            print(f"{'blend-' + head + '-' + kind + '>' + format(thr, '.2f'):30s} "
                  f"{m['top1']:>4}/{m['n']:<3} {m['top3']:>4}/{m['n']:<3} "
                  f"{m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} {ppq:8.1f} {p:+7.3f}")
    print()

    # ---- also a replace variant (pick32 equivalent) for reference --------
    pq, ppq, pts, _ = build(recs, "maxsim", 0.0, use_head=False)
    ranks = [rank_of(pq[i], byidx[i]["names"], byidx[i]["targets"]) for i in sorted(scored)]
    m = metrics(ranks)
    p, _ = bc.corr_with_n(pts)
    print(f"{'pick32 (replace, ref)':26s} {m['top1']:>4}/{m['n']:<3} "
          f"{m['top3']:>4}/{m['n']:<3} {m['rec10']:>4}/{m['n']:<3} {m['mrr']:8.4f} "
          f"{ppq:8.1f} {p:+7.3f}")
    print()

    # ---- C4 monotonicity, exhaustive ------------------------------------
    print("C4 — MONOTONICITY vs the SHIPPED slice (blend >= slice, ALL candidates)")
    for head in ("slice", "w0"):
      for kind in ("maxsim", "pmean"):
        pq, ppq, pts, viol = build(recs, kind, 0.0, head=head)
        total = sum(len(r["candidates"]) for r in recs)
        print(f"  head={head:5s} {kind:7s}: checked {total} candidates, violations {len(viol)}"
              + ("  -> BUG" if viol else "  -> PASS"))
        for v in viol[:5]:
            print(f"      idx {v[0]} slot {v[1]}: head {v[2]:+.4f} blend {v[3]:+.4f}")
    print()

    # ---- criteria per arm ------------------------------------------------
    print("CRITERIA")
    for head, kind, thr, m, ppq, p, _ in rows:
        c1 = (m["rec10"] >= 46 and m["top3"] >= 41 and m["top1"] >= 36
              and m["mrr"] >= 0.8133)
        c2 = ppq <= 1.5 * base
        c3 = abs(p) < 0.20
        verdict = "PASS" if (c1 and c2 and c3) else "fail"
        print(f"  blend-{head}-{kind:6s} >{thr:.2f}: C1={'Y' if c1 else 'n'} "
              f"C2={'Y' if c2 else 'n'} C3={'Y' if c3 else 'n'}  -> {verdict}")
    print()

    # ---- per-query detail for the best arm -------------------------------
    # C4 is part of the gate, not a separate note. An arm that is not monotone
    # against the SHIPPED slice cannot be the recommendation however good its
    # metrics look -- that is exactly how the w0 arms would otherwise be picked.
    viol_by_head = {}
    for head in ("slice", "w0"):
        _, _, _, v = build(recs, "maxsim", 0.0, head=head)
        viol_by_head[head] = len(v)
    best = None
    for head, kind, thr, m, ppq, p, ranks in rows:
        if (m["rec10"] >= 46 and m["top3"] >= 41 and m["top1"] >= 36
                and m["mrr"] >= 0.8133 and ppq <= 1.5 * base and abs(p) < 0.20
                and viol_by_head.get(head, 1) == 0):
            if best is None or m["mrr"] > best[3]["mrr"]:
                best = (head, kind, thr, m, ppq, p, ranks)
    if best:
        head, kind, thr, m, ppq, p, ranks = best
        print(f"BEST PASSING ARM: blend-{head}-{kind} >{thr:.2f} "
              f"(top1 {m['top1']} top3 {m['top3']} found {m['rec10']} MRR {m['mrr']:.4f} "
              f"{ppq:.1f} pairs/q corr {p:+.3f})")
        print("  per-query rank changes vs A:")
        for i, rk in zip(sorted(scored), ranks):
            a = ref[i]["rank_A"]
            if rk != a:
                print(f"    idx {i:>2}: {a} -> {rk}   {byidx[i]['query'][:50]}")
    else:
        print("NO ARM PASSES ALL CRITERIA (C4 violations by head term: "
              + ", ".join(f"{k}={v}" for k, v in viol_by_head.items()) + ")")
    print()

    for i in (40, 42, 17, 13, 14, 5):
        if i not in byidx:
            continue
        r = byidx[i]
        print(f"idx {i}: A={ref[i]['rank_A']} targets={r['targets']}")
        for c in r["candidates"]:
            if c["name"] in r["targets"]:
                print(f"   rel {c['name']}: head={c['head_logit']:+.4f} "
                      f"maxsim_win={c['maxsim_logit']:+.4f}(conf {c['maxsim_conf']:.3f}, "
                      f"win#{c['maxsim_pick']}) pmean={c['pmean_logit']:+.4f}"
                      f"(conf {c['pmean_conf']:.3f}) n_win={c['n_windows']} "
                      f"windowed={c['windowed']}")
    json.dump({"repro": [{"head": h, "picker": k, "thr": t,
                          "metrics": m, "pairs_q": pq, "corr": p}
                         for h, k, t, m, pq, p, _ in rows],
               "reference_A": ra,
               "best": None if not best else {"head": best[0], "picker": best[1],
                                              "thr": best[2], "metrics": best[3],
                                              "pairs_q": best[4], "corr": best[5]}},
              open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
