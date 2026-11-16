#!/usr/bin/env python
"""Independent hand-recomputation of the native-context CoREB metrics.

Deliberately does NOT import the harness's scoring code. Reads the raw
`ranked` lists that coreb_native.py wrote and re-derives, from the qrels alone:

  graded nDCG@10 : gain rel=2 -> 2.0, rel=1 -> 0.5, DCG = sum g_i / log2(i+1)
                   with the i=0 term undiscounted; IDCG over the ideal ordering.
  rel2 recall@10 : distinct rel=2 docs in the top-10, capped at |rel2|, over |rel2|.

Then compares to the summary the harness wrote. Any mismatch is a harness bug.

Usage: verify_native.py <summary+ranked json> [<label>]
"""
import json
import math
import sys


def dcg(gains):
    s = 0.0
    for i, g in enumerate(gains):
        s += g if i == 0 else g / math.log2(i + 1)
    return s


def main():
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else path
    GATE = "/media/ray/data/maintainance/basic-RE/egr/bench/bekko-embedding-v1/gate-results"
    d = json.load(open(f"{GATE}/coreb_v2603.json"))
    rel_by_q = {}
    for r in d["qrels"]:
        rel_by_q.setdefault(r["query_id"], {})[r["doc_id"]] = r["relevance"]

    rec = json.load(open(path))
    ranked = rec["ranked"]
    summary = rec["summary"]

    gmap = {2: 2.0, 1: 0.5}
    nds, rcs = [], []
    hits_total, rel2_total = 0, 0
    for r in ranked:
        rels = rel_by_q.get(r["query_id"], {})
        top = r["ranked"][:10]
        gains = [gmap.get(rels.get(x), 0.0) for x in top]
        ideal_gains = sorted((gmap[g] for g in rels.values()), reverse=True)[:10]
        idcg = dcg(ideal_gains)
        nds.append(dcg(gains) / idcg if idcg > 0 else 0.0)
        rel2 = {k for k, g in rels.items() if g == 2}
        if rel2:
            hits_total += len({x for x in top if x in rel2})
            rel2_total += len(rel2)

    # mean of per-query recall, which is what the harness reports (capped ratio)
    per_q = []
    for r in ranked:
        rels = rel_by_q.get(r["query_id"], {})
        rel2 = {k for k, g in rels.items() if g == 2}
        if rel2:
            per_q.append(len({x for x in r["ranked"][:10] if x in rel2}) / len(rel2))

    hand_ndcg = sum(nds) / len(nds)
    hand_rec = sum(per_q) / len(per_q)

    print(f"== hand-check: {label} ==")
    print(f"  queries scored          : {len(nds)}")
    print(f"  hand graded nDCG@10     : {hand_ndcg:.6f}   harness {summary['graded_ndcg@10']}")
    print(f"  hand rel2 recall@10     : {hand_rec:.6f}   harness {summary['recall@10_rel2']}")
    print(f"  (numerator) rel2 hits   : {hits_total}   (denominator) rel2 docs: {rel2_total}")
    print(f"  match nDCG  : {abs(hand_ndcg - summary['graded_ndcg@10']) < 5e-4}")
    print(f"  match rec@10: {abs(hand_rec - summary['recall@10_rel2']) < 5e-4}")
    return 0 if (abs(hand_ndcg - summary["graded_ndcg@10"]) < 5e-4
                 and abs(hand_rec - summary["recall@10_rel2"]) < 5e-4) else 1


if __name__ == "__main__":
    sys.exit(main())
