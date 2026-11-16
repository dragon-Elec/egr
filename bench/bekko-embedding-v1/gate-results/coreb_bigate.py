#!/usr/bin/env python
"""Stratum C: CoREB v2603 text2code, bi-encoder python-cosine scoring.

egr does NOT ship bekko, so there is no binary path here. Instead we embed the
code corpus and the queries with the SAME tokenizer + ceremony as the gate
strata, rank each query's corpus by cosine, and score with run_baseline.py's
post-a33da42 formulas EXACTLY:

  graded nDCG@10 : gain rel=2 -> 2.0, rel=1 -> 0.5; DCG log2 discount.
  recall@10_rel2 : (# distinct rel=2 docs in top-10, capped at pool size) / (# rel=2).

Deviation to state: python-cosine embeds each corpus doc as ONE vector
(truncated at 2048 tok), whereas `egr quick` chunks long docs (>2000 chars) into
multiple searchable units. The dedup-capped recall tolerates both. Numbers are
therefore NOT the binary's; they are a bi-encoder cosine baseline on the same
qrels/ids.

Reads coreb_v2603.json (produced by prep_coreb.py with the parquet venv).
ONE model per process. Usage: coreb_bigate.py --model bekko|f2llm
Writes coreb_<model>_t2c.json with per-query ranked code_ids + summary.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bigate_lib import make, rss_mb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def dcg(gains):
    return sum(g / (1.0 if i == 0 else math.log2(i + 1)) for i, g in enumerate(gains))


def load_payload():
    d = json.load(open(f"{HERE}/coreb_v2603.json"))
    rel_by_q = {}
    for r in d["qrels"]:
        rel_by_q.setdefault(r["query_id"], {})[r["doc_id"]] = r["relevance"]
    return d["queries"], d["corpus"], rel_by_q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bekko", "f2llm"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="first-N queries (0 = all 1123)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    queries, corpus, rel_by_q = load_payload()
    qids = [q["query_id"] for q in queries]
    qtext = {q["query_id"]: q["query"] for q in queries}
    subtype = {q["query_id"]: q["sub_query_type"] for q in queries}
    doc_ids = [c["code_id"] for c in corpus]
    doc_texts = [c["code"] for c in corpus]
    print(f"loaded {len(queries)} queries, {len(doc_ids)} docs", flush=True)
    print("first parsed query:", repr(qtext[qids[0]][:70]), flush=True)

    m = make(a.model)
    print(f"model {a.model} loaded  RSS {rss_mb():.1f} MB", flush=True)

    t0 = time.time()
    doc_vecs = m.embed([m.ceremony_doc(did, txt) for did, txt in zip(doc_ids, doc_texts)])
    print(f"embedded {len(doc_vecs)} docs in {time.time()-t0:.1f}s  RSS {rss_mb():.1f} MB", flush=True)

    run_qids = qids[: a.limit] if a.limit else qids

    if a.dry_run:
        qid = run_qids[0]
        qv = m.embed([m.ceremony_query(qtext[qid])])[0]
        order = np.argsort(-(doc_vecs @ qv))
        rels = rel_by_q.get(qid, {})
        print(json.dumps({"query_id": qid, "query": qtext[qid][:60],
                          "n_rel2": sum(1 for v in rels.values() if v == 2),
                          "top5": [doc_ids[i] for i in order[:5]]}), flush=True)
        return

    ranked_all = []
    ndcgs, recalls = [], []
    by_type = {}
    for i, qid in enumerate(run_qids):
        qv = m.embed([m.ceremony_query(qtext[qid])])[0]
        order = np.argsort(-(doc_vecs @ qv))
        ranked = [doc_ids[j] for j in order[: a.k]]
        ranked_all.append({"query_id": qid, "ranked": ranked})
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
            print(f"  [{i+1}/{len(run_qids)}] ndcg so far {sum(ndcgs)/len(ndcgs):.4f}", flush=True)

    mean = lambda x: sum(x) / len(x) if x else 0.0  # noqa: E731
    summary = {
        "model": a.model,
        "release": "v2603",
        "subset": "full" if not a.limit else f"first {a.limit}",
        "n_queries": len(run_qids),
        "n_scored": len(ndcgs),
        "graded_ndcg@10": round(mean(ndcgs), 4),
        "recall@10_rel2": round(mean(recalls), 4),
        "per_sub_query_type": [
            {"sub_query_type": t, "n": v[0], "graded_ndcg@10": round(v[1] / v[0], 4),
             "recall@10_rel2": round(v[2] / v[3], 4) if v[3] else 0.0, "n_rel2": v[3]}
            for t, v in sorted(by_type.items())
        ],
    }
    json.dump({"summary": summary, "ranked": ranked_all},
              open(f"{HERE}/coreb_{a.model}_t2c.json", "w"))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
