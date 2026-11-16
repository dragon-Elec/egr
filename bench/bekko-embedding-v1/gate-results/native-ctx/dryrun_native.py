#!/usr/bin/env python
"""Dry-run for the native-context CoREB re-embed: ONE model session, the longest
docs + one query, print the record, exit.

Answers the questions that must be answered before a 1123-query run:
  1. Does a doc longer than the gate's 2048 encode to its TRUE length under
     enable_truncation(8192)? (If the ceiling were binding the encoded length
     would equal the ceiling exactly.)
  2. Does one long-row forward pass complete, and how long does it take?
  3. Does the ranking record look sane (top-5 ids, rel2 count, cosines)?
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bigate_native import make_native, rss_mb  # noqa: E402

GATE = "/media/ray/data/maintainance/basic-RE/egr/bench/bekko-embedding-v1/gate-results"


def main():
    d = json.load(open(f"{GATE}/coreb_v2603.json"))
    doc_ids = [c["code_id"] for c in d["corpus"]]
    doc_texts = [c["code"] for c in d["corpus"]]
    qtext = {q["query_id"]: q["query"] for q in d["queries"]}
    rel_by_q = {}
    for r in d["qrels"]:
        rel_by_q.setdefault(r["query_id"], {})[r["doc_id"]] = r["relevance"]

    m = make_native("bekko")
    print(f"model loaded MAX_TOK={m.max_tok} RSS {rss_mb():.1f} MB", flush=True)

    lens = [m.tok_len(t) for t in doc_texts]
    order = sorted(range(len(lens)), key=lambda i: -lens[i])[:3]
    print("\n-- longest 3 docs, un-truncated token length --")
    for i in order:
        enc = m.tok.encode(doc_texts[i]).ids
        print(f"  {doc_ids[i]}  true_len={lens[i]}  encoded_len={len(enc)}  "
              f"ceiling={m.max_tok}  is_pinned={len(enc) == m.max_tok and lens[i] > m.max_tok}")

    t0 = time.time()
    vecs = m.embed([m.ceremony_doc(doc_ids[i], doc_texts[i]) for i in order], label="drydocs")
    print(f"\n-- {len(order)} long docs embedded in {time.time()-t0:.1f}s  "
          f"RSS {rss_mb():.1f} MB  norms={[round(float(np.linalg.norm(v)),5) for v in vecs]}")

    qid = d["queries"][0]["query_id"]
    t1 = time.time()
    qv = m.embed([m.ceremony_query(qtext[qid])], label="dryquery")[0]
    sc = vecs @ qv
    print(f"-- query {qid} embedded in {time.time()-t1:.2f}s  qnorm={np.linalg.norm(qv):.4f}")
    rec = {"query_id": qid, "query": qtext[qid][:70],
           "n_rel2_in_pool": sum(1 for v in rel_by_q.get(qid, {}).values() if v == 2),
           "longest_docs_scored": [{"code_id": doc_ids[i], "tok_len": lens[i],
                                    "cos": round(float(c), 6)} for i, c in zip(order, sc)],
           "max_tok": m.max_tok}
    print(json.dumps(rec, indent=1))

    pinned = sum(1 for L in lens if L > m.max_tok)
    print(f"\ndocs with true_len > ceiling={m.max_tok}: {pinned}  "
          f"(0 => nothing in this corpus is truncated at native context)")
    json.dump(rec, open(f"{HERE}/dryrun_native.json", "w"), indent=1)


if __name__ == "__main__":
    main()
