#!/usr/bin/env python
"""Build Stratum-B (StackOverflow-QA) eval pools, the SAME recipe as
bench/ettin-reranker/evalgate.py produced for cosqa/csn_py:

  Pool A: 1 relevant + 27 random distractors from a 4k-sampled corpus subset
          (relevant force-included).
  Pool B: BM25 top-28 via sqlite3 FTS5 (egr's fts_query port), random-topped-up.
  Slice : first 660 chars (uniform with the committed cosqa/csn_py subsets).
  Sample: pairs[::step][:150] over the 1994 test pairs (step=13 -> 153 -> 150),
          the exact step-sampling evalgate.py used.

SO-QA is binary same-index 1:1 (IMPORT.md): query q<i> -> answer d<i>, test
partition n=1994. Distractors are other rows' accepted answers.

Run with the parquet venv (pandas/pyarrow):
  /tmp/opencode/parquet-venv/bin/python build_soqa_pools.py
Writes pools_soqa.json + subset_soqa.json into this directory.
"""
import json
import os
import random
import sqlite3

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = "/media/ray/data/maintainance/basic-RE/egr"
DATA = f"{EGR}/bench/stackoverflow-qa/data"
SLICE = 660
N_DISTRACTORS = 27
POOL_SAMPLE = 4000
SEED = 13  # cosqa used 7, csn_py used 11; use a distinct documented seed


def fts_tokens(raw):
    out, cur = [], ""
    for c in raw:
        if c.isalnum() or c == "_":
            cur += c
        elif cur:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def fts_query(raw):
    return " ".join(f'"{t}"*' for t in fts_tokens(raw))


def main():
    q = pd.read_parquet(f"{DATA}/queries.parquet")
    c = pd.read_parquet(f"{DATA}/corpus.parquet")
    qt = q[q["partition"] == "test"].reset_index(drop=True)
    ct = c[c["partition"] == "test"].reset_index(drop=True)
    assert len(qt) == 1994 and len(ct) == 1994, (len(qt), len(ct))
    # same-index pairing: q<i>.text is the query for d<i>.text
    pairs = list(zip(qt["text"].astype(str), ct["text"].astype(str)))
    print("first parsed pair:", repr(pairs[0][0][:60]), "->", repr(pairs[0][1][:60]), flush=True)
    # Schema sanity (AGENTS.md): the test partition's first query is an HTML/CSS
    # question, NOT the train row's sphinxsearch line. Assert a plausible query
    # (non-empty, multi-word, not a header/column artifact).
    _q0 = pairs[0][0]
    assert _q0.strip() and len(_q0.split()) >= 3 and "div" in _q0.lower(), \
        f"query column wrong - aborting: {_q0!r}"

    rng = random.Random(SEED)
    # distractor + FTS corpus: 4k random sample of the FULL corpus (all partitions),
    # exactly as evalgate.py sampled cosqa (subset_idx over corpus_rows).
    corpus_rows = c["text"].astype(str).tolist()
    subset_idx = rng.sample(range(len(corpus_rows)), min(POOL_SAMPLE, len(corpus_rows)))
    subset = [corpus_rows[i] for i in subset_idx]
    sub_ids = set(subset_idx)
    rowpos = {i: p for p, i in enumerate(subset_idx)}
    # map test answer text -> its row index in the full corpus list (by _id)
    cid_pos = {r["_id"]: i for i, r in enumerate(c.to_dict("records"))}

    step = max(1, len(pairs) // 150)
    sampled = pairs[::step][:150]

    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
    db.executemany("INSERT INTO t(body) VALUES (?)", [(s,) for s in subset])

    out = []
    for i, (qtext, rel_text) in enumerate(sampled):
        full_idx = cid_pos[ct["_id"][i * step]]  # answer doc of this sampled pair
        if full_idx not in sub_ids:
            slot = rng.randrange(len(subset))
            old = subset_idx[slot]
            subset_idx[slot] = full_idx
            sub_ids.discard(old)
            sub_ids.add(full_idx)
            subset[slot] = corpus_rows[full_idx]
            rowpos[full_idx] = slot
            db.execute("INSERT INTO t(body) VALUES (?)", (rel_text,))
        rel_slot = rowpos[full_idx]

        fq = fts_query(qtext)
        bm25 = []
        if fq:
            try:
                rows = db.execute(
                    "SELECT rowid, bm25(t) FROM t WHERE t MATCH ? ORDER BY bm25(t) LIMIT 28",
                    (fq,)).fetchall()
                bm25 = [r[0] - 1 for r in rows]
            except sqlite3.OperationalError:
                bm25 = []
        pool_b = list(dict.fromkeys(bm25))
        while len(pool_b) < 28:
            cand = rng.randrange(len(subset))
            if cand not in pool_b:
                pool_b.append(cand)
        pool_a = [rel_slot]
        while len(pool_a) < 28:
            cand = rng.randrange(len(subset))
            if cand != rel_slot and cand not in pool_a:
                pool_a.append(cand)
        rng.shuffle(pool_a)
        rng.shuffle(pool_b)
        out.append({"query": qtext, "rel_slot": rel_slot, "pool_a": pool_a, "pool_b": pool_b,
                    "bm25_raw_count": len(bm25), "bm25_has_rel": rel_slot in set(bm25)})

    subset_payload = [{"_id": c["_id"].iloc[i], "text": t[:SLICE]} for i, t in zip(subset_idx, subset)]
    with open(f"{HERE}/subset_soqa.json", "w") as f:
        json.dump(subset_payload, f)
    with open(f"{HERE}/pools_soqa.json", "w") as f:
        json.dump(out, f)
    n_b_rel = sum(1 for o in out if o["bm25_has_rel"])
    raw = sorted(o["bm25_raw_count"] for o in out)
    print(f"soqa: {len(out)} queries, subset {len(subset)} docs, pool B rel-hits {n_b_rel}/{len(out)}, "
          f"median bm25 raw {raw[len(raw)//2]}", flush=True)


if __name__ == "__main__":
    main()
