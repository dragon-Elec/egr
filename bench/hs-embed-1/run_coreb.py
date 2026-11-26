#!/usr/bin/env python3
"""CoREB v2603 T2C with an embedder alone: embed corpus once, rank queries by cosine.

Scores with score.py — the same metric code that reproduces the banked
`egr quick` baseline, so the two instruments share one scorer and differ only in
where the ranked list comes from.

Deviation to state (identical to the bekko lane,
bench/bekko-embedding-v1/gate-results/coreb_bigate.py): one vector per corpus DOC,
truncated at 2,048 tokens, whereas the `egr quick` baseline chunks docs >2,000
chars into several searchable units. The dedup-capped rel2 recall tolerates both,
but these are embedder-alone numbers and are NOT the binary's.

2,048 is also the cap the f2llm comparator was measured with (bigate_lib.MAX_TOK),
so the comparison is like-for-like. 39 of 1,744 docs (2.2%) lose their tail.

Vectors are cached with --save-vecs so the MRL dims (256/128/64) cost no model
pass: truncation + renormalisation is a post-process on the 384-dim output.

Usage:
  python3 run_coreb.py --model hs --out results/hs-embed-1-dim384.json \
      --save-vecs results/hs-embed-1-vecs.npz
  python3 run_coreb.py --load-vecs results/hs-embed-1-vecs.npz --dim 64 \
      --out results/hs-embed-1-dim64.json
  python3 run_coreb.py --model f2llm --out results/f2llm-dim384.json   # cross-check
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score import load_payload, score  # noqa: E402
from hsembed_lib import HsEmbed, l2, rss_mb  # noqa: E402


def f2llm_adapter():
    """Reuse the bekko lane's f2llm wrapper verbatim (same tokenizer + ceremony)."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE),
                                    "bekko-embedding-v1/gate-results"))
    from bigate_lib import F2llm  # noqa: E402

    return F2llm()


def embed_all(m, texts: list[str], page: int, label: str) -> np.ndarray:
    """Paged, length-sorted embedding when the wrapper supports it."""
    if hasattr(m, "embed_sorted"):
        return m.embed_sorted(texts, page=page, label=label)
    return m.embed(texts)  # bigate_lib.F2llm batches by the same attention rule


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hs", choices=["hs", "f2llm"])
    ap.add_argument("--dim", type=int, default=384, help="MRL truncation dim")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="first-N queries (0 = all 1123)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-vecs", default=None)
    ap.add_argument("--load-vecs", default=None)
    a = ap.parse_args()

    queries, corpus, rel_by_q = load_payload()
    qids = [q["query_id"] for q in queries]
    qtext = {q["query_id"]: q["query"] for q in queries}
    subtype = {q["query_id"]: q["sub_query_type"] for q in queries}
    doc_ids = [c["code_id"] for c in corpus]
    doc_texts = [c["code"] for c in corpus]
    print(f"loaded {len(qids)} queries, {len(doc_ids)} docs", flush=True)
    print("first parsed query:", repr(qtext[qids[0]][:70]), flush=True)

    load_s = doc_s = q_s = 0.0
    run_qids = qids[: a.limit] if a.limit else qids
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    if a.load_vecs:
        z = np.load(os.path.join(HERE, a.load_vecs) if not os.path.isabs(a.load_vecs) else a.load_vecs)
        doc_vecs, q_vecs = z["docs"], z["queries"]
        assert list(z["doc_ids"]) == doc_ids, "cached doc order differs from payload"
        assert list(z["query_ids"]) == qids, "cached query order differs from payload"
        print(f"loaded cached vectors: docs {doc_vecs.shape}, queries {q_vecs.shape}", flush=True)
    else:
        t0 = time.time()
        # 2,048 bounds one forward as well as matching the comparator: at 8192
        # tokens the global layers' scores are 6 heads x 8192^2 x 4 B = 1.6 GB for
        # a single layer, which this box does not have (the brief's 8192 context
        # is real, and unusable here for long docs).
        m = HsEmbed(max_tok=2048) if a.model == "hs" else f2llm_adapter()
        load_s = time.time() - t0
        print(f"{a.model} loaded in {load_s:.2f}s  peak RSS {rss_mb():.1f} MB", flush=True)

        t0 = time.time()
        doc_vecs = embed_all(
            m, [m.ceremony_doc(did, txt) for did, txt in zip(doc_ids, doc_texts)], 192, "docs"
        )
        doc_s = time.time() - t0
        print(f"embedded {len(doc_vecs)} docs in {doc_s:.1f}s "
              f"({len(doc_vecs) / doc_s:.1f} docs/s)  peak RSS {rss_mb():.0f} MB", flush=True)

        if a.dry_run:
            qid = run_qids[0]
            qv = embed_all(m, [m.ceremony_query(qtext[qid])], 64, "q")[0]
            order = np.argsort(-(doc_vecs @ qv))
            rels = rel_by_q.get(qid, {})
            print(json.dumps({"query_id": qid, "n_rel2": sum(1 for v in rels.values() if v == 2),
                              "top5": [doc_ids[i] for i in order[:5]],
                              "top5_rel": [rels.get(doc_ids[i]) for i in order[:5]]}), flush=True)
            return 0

        t0 = time.time()
        q_vecs = embed_all(m, [m.ceremony_query(qtext[q]) for q in run_qids], 512, "queries")
        q_s = time.time() - t0
        print(f"embedded {len(q_vecs)} queries in {q_s:.2f}s "
              f"({len(q_vecs) / q_s:.1f} q/s)  peak RSS {rss_mb():.0f} MB", flush=True)

        if a.save_vecs:
            np.savez(os.path.join(HERE, a.save_vecs), docs=doc_vecs, queries=q_vecs,
                     doc_ids=np.array(doc_ids), query_ids=np.array(qids))
            print(f"saved vectors to {a.save_vecs}", flush=True)

    if a.dim < doc_vecs.shape[1]:
        # MRL: truncate the prefix, then re-normalise (a prefix is not unit length).
        doc_vecs, q_vecs = l2(doc_vecs[:, : a.dim]), l2(q_vecs[:, : a.dim])
    else:
        doc_vecs, q_vecs = l2(doc_vecs), l2(q_vecs)

    scores = q_vecs @ doc_vecs.T  # both sides unit length -> cosine
    ranked_all = []
    for i in range(len(run_qids)):
        order = np.argsort(-scores[i])[: a.k]
        ranked_all.append({"query_id": run_qids[i], "ranked": [doc_ids[j] for j in order]})

    s = score(ranked_all, rel_by_q, subtype, a.k)
    out = {
        "summary": {
            "model": "hs-embed-1" if a.model == "hs" else "f2llm-80m-q8",
            "dim": a.dim,
            "release": "v2603",
            "subset": "full" if not a.limit else f"first {a.limit}",
            "max_tok": 2048,
            "load_s": round(load_s, 2),
            "doc_embed_s": round(doc_s, 1),
            "query_embed_s": round(q_s, 2),
            "peak_rss_mb": round(rss_mb(), 1),
            **s,
        },
        "ranked": ranked_all,
    }
    path = os.path.join(HERE, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"))
    print(json.dumps(out["summary"], indent=1), flush=True)
    print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
