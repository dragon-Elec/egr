#!/usr/bin/env python3
"""Score jina arms against hs1-A and the PRE-REGISTERED criteria.

Definitions are metrics.py's (committed, unchanged): a query is SCORED when its
expected basename is in the candidate union; a candidate-set miss is reported
separately and never counted as a win or a silent denominator shift.
"""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# This harness runs from /tmp/opencode; the committed hs1 arm is joined by an
# explicit path so a moved harness cannot silently read a different pool.
HS1 = os.environ.get("EGR_HS1_DIR") or "/media/ray/data/maintainance/basic-RE/egr/bench/window-locator-hs1"
sys.path.insert(0, os.path.join(os.path.dirname(HS1), "window-locator"))


def summarize(recs, key):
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


def row(label, m):
    n = m["n"]
    return (f"{label:24s} {n:3d} {m['top1']:>4}/{n:<3} {m['top3']:>4}/{n:<3} "
            f"{m['rec10']:>4}/{n:<3} {m['mrr']:7.4f}")


def main():
    jp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "jina_arms.json")
    d = json.load(open(jp))
    hs1 = json.load(open(os.path.join(HS1, "arms.json")))
    recs = d["records"]

    # join hs1-A onto the jina records by idx
    h_by_idx = {r["idx"]: r for r in hs1["records"]}
    for r in recs:
        r["rank_hs1-A"] = h_by_idx[r["idx"]].get("rank_A")
    assert [r["idx"] for r in recs] == sorted(r["idx"] for r in recs)

    print(f"jina artifact: {d['artifact']}")
    print(f"ceremony ids:  {d['ceremony_ids']}  (<s> A </s> </s> B </s>, cls=0 sep=2)")
    print(f"pools:         {d['pools']}")
    print(f"hs1 artifact:  {hs1['artifact']}  (Arm A reused, hs1 not loaded here)")
    print(f"pairs scored:  {d['n_pairs']}   max pair tokens: {d['max_pair_tokens']} "
          f"(ceiling 8192)")
    n512 = sum(1 for L in d["pair_lens"]["J-whole"] if L == 512)
    print(f"pairs exactly at 512 tokens: {n512}  (must be 0 — no truncation)")
    for arm in ("J-slice", "J-whole"):
        L = d["pair_lens"][arm]
        print(f"  {arm:8s} pair tokens: n={len(L)} median={statistics.median(L):.0f} "
              f"max={max(L)} mean={statistics.mean(L):.0f}")
    print()

    # logit margins: a 33M judge may be flat, and a flat judge's ranks are
    # noisy in ways counts cannot show.
    print("per-query top1-vs-top2 logit margin (flat judge => noisy order)")
    for arm in ("J-slice", "J-whole"):
        gaps = []
        for r in recs:
            s = sorted(r.get(f"scores_{arm}") or [], reverse=True)
            if len(s) >= 2:
                gaps.append(s[0] - s[1])
        if gaps:
            print(f"  {arm:8s} median gap {statistics.median(gaps):.4f} "
                  f"min {min(gaps):+.4f} max {max(gaps):.4f}")
    print()

    arms = ["rank_hs1-A", "rank_J-slice", "rank_J-whole"]
    labels = {"rank_hs1-A": "hs1-A 110w slice",
              "rank_J-slice": "J-slice jina 110w",
              "rank_J-whole": "J-whole jina whole"}
    print(f"{'arm':24s} {'n':>3} {'top1':>8} {'top3':>8} {'found@10':>8} {'MRR':>7}")
    M = {}
    for k in arms:
        m = summarize(recs, k)
        M[k] = m
        print(row(labels[k], m))
    print()
    print(f"candidate-set misses (excluded, same for every arm): "
          f"{[r['idx'] for r in recs if r['rank_hs1-A'] is None]}")
    print()

    # ---- C1 reproduction gate ------------------------------------------
    a = M["rank_hs1-A"]; s = M["rank_J-slice"]; w = M["rank_J-whole"]
    print("C1 — reproduction gate (jina-slice vs hs1-A)")
    c1 = s["top1"] >= a["top1"] - 6 and s["rec10"] >= a["rec10"] - 6
    print(f"  top1 {s['top1']} vs hs1 {a['top1']} (need >= {a['top1']-6})")
    print(f"  found@10 {s['rec10']} vs hs1 {a['rec10']} (need >= {a['rec10']-6})")
    print(f"  -> {'IN hs1 BALLPARK' if c1 else 'OUTSIDE hs1 BALLPARK: 33M loses to 113M on quality'}")
    print()

    # ---- C2 THE DECISIVE TEST ------------------------------------------
    print("C2 — DECISIVE: J-whole vs J-slice (same model, width is the only change)")
    d_top1 = w["top1"] - s["top1"]
    d_rec10 = w["rec10"] - s["rec10"]
    d_top3 = w["top3"] - s["top3"]
    d_mrr = w["mrr"] - s["mrr"]
    print(f"  delta top1     {d_top1:+d}")
    print(f"  delta top3     {d_top3:+d}")
    print(f"  delta found@10 {d_rec10:+d}")
    print(f"  delta MRR      {d_mrr:+.4f}")
    gain = d_rec10 >= 2 or d_top1 >= 2
    no_fall = d_top3 >= 0 and d_mrr >= 0
    print(f"  gain criterion (found@10 >= +2 OR top1 >= +2): {'MET' if gain else 'NOT MET'}")
    print(f"  no-fall criterion (top3 >= 0 AND MRR >= 0):    {'MET' if no_fall else 'NOT MET'}")
    if gain and no_fall:
        print("  VERDICT: CONTEXT HELPS — full-chunk width improves a small 8k judge "
              "on every pre-registered metric")
    elif gain:
        print("  VERDICT: MIXED — gain present but a metric falls; report as mixed, "
              "not as a pass")
    else:
        print("  VERDICT: CONTEXT DOES NOT HELP — selectivity binds; the jina wide-context "
              "line is closed and the selector/loader road is strengthened")
    print()

    # ---- per-query head to head ---------------------------------------
    both = [r for r in recs if r["rank_J-slice"] is not None and r["rank_J-whole"] is not None]
    imp = [r["idx"] for r in both if r["rank_J-whole"] < r["rank_J-slice"]]
    wor = [r["idx"] for r in both if r["rank_J-whole"] > r["rank_J-slice"]]
    sam = [r["idx"] for r in both if r["rank_J-whole"] == r["rank_J-slice"]]
    print(f"per-query J-whole vs J-slice: improved {len(imp)} {imp}")
    print(f"                              worsened {len(wor)} {wor}")
    print(f"                              unchanged {len(sam)}")
    # Queries where the arms CANNOT differ: every candidate is <=110 words.
    identical_possible = [r["idx"] for r in recs
                          if max(r.get("rel_word_counts") or [0]) <= 110]
    print(f"queries whose relevant chunk is <=110 words (arms are near-identical by "
          f"construction): {len(identical_possible)}")
    print()

    # ---- C4 per stratum ------------------------------------------------
    print("C4 — per stratum (top1 / top3 / found@10 / MRR)")
    for st in ("lexical", "semantic"):
        sub = [r for r in recs if r["stratum"] == st]
        print(f"  {st} (n_total={len(sub)})")
        for k in arms:
            m = summarize(sub, k)
            print(f"    {labels[k]:24s} {m['top1']:>2}/{m['n']:<2} {m['top3']:>2}/{m['n']:<2} "
                  f"{m['rec10']:>2}/{m['n']:<2} {m['mrr']:.4f}")
    print()

    # ---- C3 latency ----------------------------------------------------
    print("C3 — latency (REPLICA: python ORT 1.27 CPU, intra=6; shipped is ORT 1.31/Rust)")
    n_q = len(recs)
    runs = d.get("runs") or []
    for arm in ("J-slice", "J-whole"):
        per_query = [r.get(f"ms_{arm}") for r in recs if r.get(f"ms_{arm}") is not None]
        if per_query:
            print(f"  {arm:8s} per-query median {statistics.median(per_query):7.1f} ms  "
                  f"p90 {sorted(per_query)[int(0.9*len(per_query))-1]:7.1f} ms  "
                  f"total {d['timings_s'][arm]*1000:7.0f} ms -> x50 "
                  f"{statistics.median(per_query)*50:7.0f} ms")
    if runs:
        print("  across repeat runs (same pools, same session config):")
        for arm in ("J-slice", "J-whole"):
            tot = [rr["timings_s"][arm] * 1000 for rr in runs]
            print(f"    {arm:8s} run totals ms: " +
                  " ".join(f"{t:.0f}" for t in tot) +
                  f"  -> MEDIAN {statistics.median(tot):.0f} ms per 50-query run")
    print(f"  session load {d['load_s']*1000:.0f} ms (excluded from the arm numbers)")
    print("  hs1 on record (REPLICA, that lane): ~800 ms/slice run, ~1028 ms/whole run")
    print()

    # ---- the queries that motivated the probe --------------------------
    print("THE MOTIVATING QUERIES (relevant chunk > 110 words): rank per arm")
    for r in recs:
        if max(r.get("rel_word_counts") or [0]) > 110:
            print(f"  idx {r['idx']:>2} {r['stratum'][:4]} words={r['rel_word_counts']} "
                  f"hs1-A={r['rank_hs1-A']} J-slice={r['rank_J-slice']} "
                  f"J-whole={r['rank_J-whole']}  {r['query'][:50]!r}")


if __name__ == "__main__":
    main()
