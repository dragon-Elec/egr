#!/usr/bin/env python
"""Build eval pools for CosQA + CodeSearchNet-python.

Pool A: 1 relevant + 27 random distractors (from a 4k-sampled corpus subset).
Pool B: BM25 top-28 via sqlite3 FTS5, egr's fts_query port (quote tokens,
prefix-star, implicit AND), topped up with random distractors when FTS
returns < 28.

Slice rule (uniform): first 660 chars, char-boundary; whole doc if shorter.
Deterministic seeds throughout. Output: pools_<dataset>.json
"""
import json, random, re, sqlite3, sys, unicodedata

PROBE = "/tmp/opencode/ettin-probe"
SLICE = 660
N_DISTRACTORS = 27
POOL_SAMPLE = 4000  # distractor pool + FTS corpus subset per dataset

def fts_tokens(raw):
    out, cur = [], ""
    for c in raw:
        if c.isalnum() or c == "_":
            cur += c
        elif cur:
            out.append(cur); cur = ""
    if cur:
        out.append(cur)
    return out

def fts_query(raw):
    return " ".join(f'"{t}"*' for t in fts_tokens(raw))

def load_cosqa():
    import pyarrow.parquet as pq
    queries = pq.read_table(f"{PROBE}/data/cosqa-queries.parquet").to_pylist()
    corpus = pq.read_table(f"{PROBE}/data/cosqa-corpus.parquet").to_pylist()
    qrels = pq.read_table(f"{PROBE}/data/cosqa-qrels-test.parquet").to_pylist()
    qmap = {r["_id"]: r for r in queries}
    dmap = {r["_id"]: r for r in corpus}
    pairs = []
    for qr in qrels:
        q = qmap.get(qr["query-id"]); d = dmap.get(qr["corpus-id"])
        if q and d and (qr["score"] == 1 or str(qr["score"]) == "1"):
            pairs.append((q["text"], d))
    return pairs

def load_csn_py():
    import pyarrow.parquet as pq
    queries = pq.read_table(f"{PROBE}/data/csn-py-queries.parquet").to_pylist()
    corpus = pq.read_table(f"{PROBE}/data/csn-py-corpus.parquet").to_pylist()
    qrels = pq.read_table(f"{PROBE}/data/csn-py-qrels-test.parquet").to_pylist()
    qmap = {r["_id"]: r for r in queries}
    dmap = {r["_id"]: r for r in corpus}
    pairs = []
    for qr in qrels:
        q = qmap.get(qr["query_id"]); d = dmap.get(qr["corpus_id"])
        if q and d and (qr["score"] == 1 or str(qr["score"]) == "1"):
            pairs.append((q["text"], d))
    return pairs

def build_pools(pairs, name):
    rng = random.Random(7 if name == "cosqa" else 11)
    n_target = 150
    step = max(1, len(pairs) // n_target)
    sampled = pairs[::step][:n_target]
    # corpus subset for distractors + FTS: 4k docs sampled from ALL docs
    all_docs = [d for _, d in pairs]  # relevant docs of all qrels
    # richer: sample from full corpus is expensive; use the relevant docs'
    # corpus union — no. We need a real pool: take the docs we have loaded plus
    # everything in `pairs`; that IS a doc sample of the corpus (each qrel doc).
    # For cosqa: 500 docs (test) — pool too small. Load more corpus docs.
    return sampled, rng

def main():
    datasets = {
        "cosqa": load_cosqa,
        "csn_py": load_csn_py,
    }
    import pyarrow.parquet as pq
    for name, loader in datasets.items():
        pairs = loader()
        rng = random.Random(7 if name == "cosqa" else 11)
        # Pool sample from the full corpus parquet for distractors + FTS subset
        if name == "cosqa":
            corpus_rows = pq.read_table(f"{PROBE}/data/cosqa-corpus.parquet").to_pylist()
        else:
            corpus_rows = pq.read_table(f"{PROBE}/data/csn-py-corpus.parquet").to_pylist()
        subset_idx = rng.sample(range(len(corpus_rows)), min(POOL_SAMPLE, len(corpus_rows)))
        subset = [corpus_rows[i] for i in subset_idx]
        sub_ids = set(subset_idx)
        rowpos = {i: p for p, i in enumerate(subset_idx)}
        idpos = {r["_id"]: i for i, r in enumerate(corpus_rows)}
        # ensure every sampled relevant doc is IN the FTS subset (recall floor)
        # sample target queries
        step = max(1, len(pairs) // 150)
        sampled = pairs[::step][:150]
        out = []
        skipped = 0
        import sqlite3
        db = sqlite3.connect(":memory:")
        db.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
        # For 4k docs this is one multi-row insert loop
        db.executemany("INSERT INTO t(body) VALUES (?)", [(r["text"],) for r in subset])
        for qtext, rel_doc in sampled:
            # locate the relevant doc by _id (object identity fails: loader
            # re-read the parquet)
            full_idx = idpos[rel_doc["_id"]]
            if full_idx not in sub_ids:
                # force-include: replace a random subset slot
                slot = rng.randrange(len(subset))
                old = subset_idx[slot]
                subset_idx[slot] = full_idx
                sub_ids.discard(old); sub_ids.add(full_idx)
                subset[slot] = corpus_rows[full_idx]
                rowpos[full_idx] = slot
                db.execute("INSERT INTO t(body) VALUES (?)", (rel_doc["text"],))
            fts_q = fts_query(qtext)
            bm25 = []
            if fts_q:
                try:
                    rows = db.execute(
                        "SELECT rowid, bm25(t) FROM t WHERE t MATCH ? ORDER BY bm25(t) LIMIT 28",
                        (fts_q,)).fetchall()
                    bm25 = [r[0] - 1 for r in rows]
                except sqlite3.OperationalError:
                    bm25 = []
            # Pool B: BM25 top-28; top up with random distractors
            pool_b = list(dict.fromkeys(bm25))
            while len(pool_b) < 28:
                cand = rng.randrange(len(subset))
                if cand not in pool_b:
                    pool_b.append(cand)
            # Pool A: relevant + 27 random
            rel_slot = rowpos[full_idx]
            pool_a = [rel_slot]
            while len(pool_a) < 28:
                cand = rng.randrange(len(subset))
                if cand != rel_slot and cand not in pool_a:
                    pool_a.append(cand)
            rng.shuffle(pool_a)
            rng.shuffle(pool_b)
            out.append({
                "query": qtext,
                "rel_slot": rel_slot,
                "pool_a": pool_a,
                "pool_b": pool_b,
                "bm25_raw_count": len(bm25),
                "bm25_has_rel": rel_slot in set(bm25),
                # store slice previews lazily; bodies pulled at rerank time
            })
        # store the subset ONCE (bodies piped to rerank runs as a sidecar npz-free jsonl.gz)
        subset_payload = [{"_id": r["_id"], "text": r["text"][:SLICE]} for r in subset]
        with open(f"{PROBE}/data/subset_{name}.json", "w") as f:
            json.dump(subset_payload, f)
        with open(f"{PROBE}/data/pools_{name}.json", "w") as f:
            json.dump(out, f)
        n_b_rel = sum(1 for o in out if o["bm25_has_rel"])
        raw_counts = sorted(o["bm25_raw_count"] for o in out) or [0]
        print(f"{name}: {len(out)} queries (skipped {skipped}), pool B contains relevant: {n_b_rel}/{len(out)}, median bm25 raw: {raw_counts[len(raw_counts)//2]}")

if __name__ == "__main__":
    main()
