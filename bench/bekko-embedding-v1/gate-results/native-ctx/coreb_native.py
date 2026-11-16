#!/usr/bin/env python
"""CoREB v2603 T2C at NATIVE bekko context (8192 instead of the gate's 2048).

Byte-for-byte the same scoring as coreb_bigate.py:
  graded nDCG@10 : gain rel=2 -> 2.0, rel=1 -> 0.5; DCG log2 discount.
  recall@10_rel2 : (# distinct rel=2 docs in top-10, capped at pool size) / (# rel=2).
Only the embedder differs (bigate_native.BekkoNative), so any delta is context.

Writes coreb_bekko_t2c_native.json. Also emits the diagnostic that bounds what
this run can possibly prove: how many rel=2 docs live in documents longer than
2048 tokens (i.e. the docs whose vectors actually change).

Usage: coreb_native.py --dry-run | --model bekko
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bigate_native import make_native, rss_mb  # noqa: E402

GATE = "/media/ray/data/maintainance/basic-RE/egr/bench/bekko-embedding-v1/gate-results"


def dcg(gains):
    return sum(g / (1.0 if i == 0 else math.log2(i + 1)) for i, g in enumerate(gains))


def load_payload():
    d = json.load(open(f"{GATE}/coreb_v2603.json"))
    rel_by_q = {}
    for r in d["qrels"]:
        rel_by_q.setdefault(r["query_id"], {})[r["doc_id"]] = r["relevance"]
    return d["queries"], d["corpus"], rel_by_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bekko", choices=["bekko"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="first-N queries (0 = all 1123)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tag", default="native", help="output filename suffix")
    a = ap.parse_args()

    queries, corpus, rel_by_q = load_payload()
    qids = [q["query_id"] for q in queries]
    qtext = {q["query_id"]: q["query"] for q in queries}
    subtype = {q["query_id"]: q["sub_query_type"] for q in queries}
    doc_ids = [c["code_id"] for c in corpus]
    doc_texts = [c["code"] for c in corpus]
    print(f"loaded {len(queries)} queries, {len(doc_ids)} docs", flush=True)
    print("first parsed query:", repr(qtext[qids[0]][:70]), flush=True)

    m = make_native(a.model)
    print(f"model {a.model} loaded  MAX_TOK={m.max_tok}  RSS {rss_mb():.1f} MB", flush=True)

    # --- sizing diagnostic: which docs change vector, and how many rel2 are in them
    doc_lens = [m.tok_len(t) for t in doc_texts]
    long_ids = {doc_ids[i] for i, L in enumerate(doc_lens) if L > 2048}
    rel2_ids = {d for rels in rel_by_q.values() for d, g in rels.items() if g == 2}
    rel2_long = rel2_ids & long_ids
    print(f"docs >2048 tok: {len(long_ids)}/{len(doc_ids)}; rel2 docs total "
          f"{len(rel2_ids)}, of which long: {len(rel2_long)} "
          f"({100.0*len(rel2_long)/max(1,len(rel2_ids)):.2f}%)", flush=True)

    t0 = time.time()
    doc_vecs = m.embed([m.ceremony_doc(did, txt) for did, txt in zip(doc_ids, doc_texts)],
                       label="docs", log_every=100)
    emb_s = time.time() - t0
    print(f"embedded {len(doc_vecs)} docs in {emb_s:.1f}s  RSS {rss_mb():.1f} MB", flush=True)

    run_qids = qids[: a.limit] if a.limit else qids

    if a.dry_run:
        qid = run_qids[0]
        qv = m.embed([m.ceremony_query(qtext[qid])], label="dryquery")[0]
        order = np.argsort(-(doc_vecs @ qv))
        rels = rel_by_q.get(qid, {})
        # eyeball: is the longest doc embedded to exactly MAX_TOK or to its true length?
        longest = max(range(len(doc_lens)), key=lambda i: doc_lens[i])
        print(json.dumps({"query_id": qid, "query": qtext[qid][:60],
                          "n_rel2": sum(1 for v in rels.values() if v == 2),
                          "top5": [doc_ids[i] for i in order[:5]],
                          "longest_doc": {"code_id": doc_ids[longest],
                                          "true_tok_len": doc_lens[longest],
                                          "max_tok": m.max_tok}}, indent=1), flush=True)
        return

    ranked_all = []
    ndcgs, recalls = [], []
    by_type = {}
    q_t0 = time.time()
    for i, qid in enumerate(run_qids):
        qv = m.embed([m.ceremony_query(qtext[qid])])[0]
        order = np.argsort(-(doc_vecs @ qv))
        ranked = [doc_ids[j] for j in order[: a.k]]
        # keep the full score vector's top-10 ids AND their cosines for the
        # independent hand-check in verify_native.py
        ranked_all.append({"query_id": qid, "ranked": ranked,
                           "scores": [round(float((doc_vecs @ qv)[j]), 6) for j in order[: a.k]]})
        rels = rel_by_q.get(qid, {})
        if rels:
            gmap = {2: 2.0, 1: 0.5}
            got = [gmap.get(rels.get(d), 0.0) for d in ranked]
            ideal = [gmap[g] for g in sorted(rels.values(), reverse=True)[: a.k]]
            nd = dcg(got) / dcg(ideal) if dcg(ideal) > 0 else 0.0
            ndcgs.append(nd)
            rel2 = {d for d, g in rels.items() if g == 2}
            rc = 0.0
            if rel2:
                hit = len({d for d in ranked if d in rel2})
                rc = min(hit, len(rel2)) / len(rel2)
                recalls.append(rc)
            t = subtype.get(qid) or "unknown"
            acc = by_type.setdefault(t, [0, 0.0, 0.0, 0])
            acc[0] += 1
            acc[1] += nd
            acc[2] += rc
            acc[3] += 1 if rel2 else 0
        if (i + 1) % 100 == 0:
            elapsed = time.time() - q_t0
            print(f"  [{i+1}/{len(run_qids)}] ndcg so far {sum(ndcgs)/len(ndcgs):.4f} "
                  f"({elapsed:.0f}s, {(i+1)/elapsed:.1f} q/s)", flush=True)

    mean = lambda x: sum(x) / len(x) if x else 0.0  # noqa: E731
    summary = {
        "model": a.model,
        "release": "v2603",
        "max_tok": m.max_tok,
        "subset": "full" if not a.limit else f"first {a.limit}",
        "n_queries": len(run_qids),
        "n_scored": len(ndcgs),
        "graded_ndcg@10": round(mean(ndcgs), 4),
        "recall@10_rel2": round(mean(recalls), 4),
        "embed_seconds": round(emb_s, 1),
        "docs_over_2048": len(long_ids),
        "docs_over_2048_tok": sorted(doc_lens, reverse=True)[:len(long_ids)] if long_ids else [],
        "rel2_docs_total": len(rel2_ids),
        "rel2_docs_over_2048": len(rel2_long),
        "per_sub_query_type": [
            {"sub_query_type": t, "n": v[0], "graded_ndcg@10": round(v[1] / v[0], 4),
             "recall@10_rel2": round(v[2] / v[3], 4) if v[3] else 0.0, "n_rel2": v[3]}
            for t, v in sorted(by_type.items())
        ],
    }
    json.dump({"summary": summary, "ranked": ranked_all},
              open(f"{HERE}/coreb_{a.model}_t2c_{a.tag}.json", "w"))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
