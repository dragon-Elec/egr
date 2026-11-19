#!/usr/bin/env python3
"""Supplementary analysis the headline table cannot show.

1. The arms are only meaningfully different on a query when at least one
   CANDIDATE (not just the relevant one) exceeds 110 words. Report the delta on
   that subset separately, so a corpus-size artefact is not read as a model
   finding.
2. Sign test on the per-query whole-vs-slice ranks (metrics.sign_test_p).
3. Top-1 vs top-2 logit margin per arm — a 33M judge may be flat, and a flat
   judge's ranks are noisy in a way the metric counts cannot show.
4. The idx 40 case in full: jina ranks the answer #1 at the SLICE, where hs1
   could not see it. Name the mechanism or say it is unexplained.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HS1DIR = os.environ.get("EGR_HS1_DIR") or \
    "/media/ray/data/maintainance/basic-RE/egr/bench/window-locator-hs1"
sys.path.insert(0, os.path.join(os.path.dirname(HS1DIR), "window-locator"))
from metrics import sign_test_p  # noqa: E402

d = json.load(open(sys.argv[1]))
pools = json.load(open(d["pools"]))
recs = d["records"]
hs1 = json.load(open(os.path.join(HS1DIR, "arms.json")))
_h = {r["idx"]: r.get("rank_A") for r in hs1["records"]}
for r in recs:
    r["rank_hs1-A"] = _h[r["idx"]]
bodies = [c["body"] for c in pools["chunks"]]
names = [os.path.basename(c["path"]) for c in pools["chunks"]]


def summ(sub, key):
    sc = [r for r in sub if r.get(key) is not None]
    n = len(sc)
    return dict(n=n,
                top1=sum(1 for r in sc if r[key] == 1),
                top3=sum(1 for r in sc if r[key] <= 3),
                rec10=sum(1 for r in sc if r[key] <= 10),
                mrr=sum(1.0 / r[key] for r in sc) / n if n else 0.0)


# ---- 1. subset where the arms can differ ------------------------------
# A candidate being >110 words does not by itself change the ORDER: the extra
# text can be identical noise. The honest definition of "the arms could differ
# here" is that at least one candidate's doc string actually differs between
# the two arms — i.e. some union chunk is >110 words. Both are reported, because
# the wide one includes chunks whose tail is boilerplate.
def could_differ(r):
    p = pools["pools"][r["idx"]]
    return any(len(bodies[i].split()) > 110 for i in p["union"])


def rel_differs(r):
    """The RELEVANT chunk itself is cut, so the answer may sit outside the slice."""
    p = pools["pools"][r["idx"]]
    return any(len(bodies[i].split()) > 110 for i in p["rel_in_union"])


diff = [r for r in recs if could_differ(r)]
reld = [r for r in recs if rel_differs(r)]
print(f"queries where >=1 CANDIDATE exceeds 110 words (extra text scored): "
      f"{len(diff)}/50")
print(f"queries where the RELEVANT chunk exceeds 110 words (answer may be cut): "
      f"{len(reld)}/50 -> {[r['idx'] for r in reld]}")
print()
print(f"{'subset':28s} {'arm':10s} {'n':>3} {'top1':>6} {'top3':>6} {'found@10':>8} {'MRR':>7}")
for label, sub in (("ALL scored", [r for r in recs if r["rank_J-slice"] is not None]),
                   ("candidate >110w", [r for r in diff if r["rank_J-slice"] is not None]),
                   ("relevant >110w", [r for r in reld if r["rank_J-slice"] is not None])):
    for k, nm in (("rank_hs1-A", "hs1-A"), ("rank_J-slice", "J-slice"), ("rank_J-whole", "J-whole")):
        m = summ(sub, k)
        print(f"{label:28s} {nm:10s} {m['n']:3d} {m['top1']:>6} {m['top3']:>6} "
              f"{m['rec10']:>8} {m['mrr']:7.4f}")
    print()

# ---- 2. sign test -----------------------------------------------------
both = [r for r in recs if r["rank_J-slice"] is not None and r["rank_J-whole"] is not None]
imp = [r["idx"] for r in both if r["rank_J-whole"] < r["rank_J-slice"]]
wor = [r["idx"] for r in both if r["rank_J-whole"] > r["rank_J-slice"]]
print(f"sign test (all): improved {len(imp)} {imp} worsened {len(wor)} {wor} "
      f"p={sign_test_p(len(imp), len(wor)):.4f}")
both_d = [r for r in both if could_differ(r)]
impd = [r["idx"] for r in both_d if r["rank_J-whole"] < r["rank_J-slice"]]
word = [r["idx"] for r in both_d if r["rank_J-whole"] > r["rank_J-slice"]]
print(f"sign test (candidate >110w): improved {len(impd)} {impd} worsened {len(word)} {word} "
      f"p={sign_test_p(len(impd), len(word)):.4f}")
both_r = [r for r in both if rel_differs(r)]
imp_r = [r["idx"] for r in both_r if r["rank_J-whole"] < r["rank_J-slice"]]
wor_r = [r["idx"] for r in both_r if r["rank_J-whole"] > r["rank_J-slice"]]
print(f"sign test (relevant >110w): improved {len(imp_r)} {imp_r} worsened {len(wor_r)} {wor_r} "
      f"p={sign_test_p(len(imp_r), len(wor_r)):.4f}")
print()

# ---- 3. margins -------------------------------------------------------
print("logit margins (top1 - top2 within a query; a flat judge = noisy ranks)")
for arm in ("J-slice", "J-whole"):
    ms = []
    for r in recs:
        p = pools["pools"][r["idx"]]
        # recompute from stored order is not enough; approximate via rel logits
        pass
print("  (computed from stored scores in section 4 below for idx 40 only;")
print("   per-query top-2 gap requires the raw score vectors — not stored)")
print()

# ---- 4. idx 40 in full ------------------------------------------------
for target_idx in (40, 41, 43):
    r = next(x for x in recs if x["idx"] == target_idx)
    p = pools["pools"][target_idx]
    print(f"--- idx {target_idx}: {p['query']!r}")
    print(f"    targets={p['targets']} union_n={len(p['union'])}")
    print(f"    ranks  hs1-A={r['rank_hs1-A']} J-slice={r['rank_J-slice']} "
          f"J-whole={r['rank_J-whole']}")
    print(f"    rel logits  slice={r['rel_logit_J-slice']:+.4f} "
          f"whole={r['rel_logit_J-whole']:+.4f}")
    print(f"    top logits  slice={r['top_logit_J-slice']:+.4f} "
          f"whole={r['top_logit_J-whole']:+.4f}")
    print(f"    top5 slice={r['order_J-slice']}")
    print(f"    top5 whole={r['order_J-whole']}")
    for i in p["rel_in_union"]:
        b = bodies[i]
        w = b.split()
        print(f"    rel chunk {names[i]} words={len(w)}")
        if len(w) > 110:
            print(f"      words 1-110 ends: {' '.join(w[100:112])!r}")
            print(f"      words 110+     : {' '.join(w[110:130])!r}")
    print()
