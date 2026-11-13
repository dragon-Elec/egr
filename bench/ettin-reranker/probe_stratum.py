#!/usr/bin/env python
"""Probe stratum: replicate egr quick's candidate pipeline over probe/corpus
(potion static leg + transient FTS5 BM25 leg, per-leg quotas, union cap 28),
then rerank the SAME union with f2llm and ettin-17m (one model per process via
--model) and report the rank of the expected chunk-set's best chunk.

Ranking rule: a query's answer is the expected file's best-ranked chunk
(any rank <= 28 counts as found; the metric is the rank of the best chunk of
the expected file within the rerank output).
"""
import argparse, json, os, re, sqlite3, sys
import numpy as np

PROBE = "/tmp/opencode/ettin-probe"
EGR = "/media/ray/data/maintainance/basic-RE/egr"
CORPUS = f"{EGR}/probe/corpus"
QUERIES = f"{EGR}/probe/queries.tsv"
UNION_CAP = 28
SLICE_WORDS = 110  # quick's rerank unit (mod.rs SLICE_WORDS)

sys.path.insert(0, PROBE)
from rerank_run import og_session, sub_batches, pad, l2
from evalgate import fts_tokens

def fts_query(raw):
    return " ".join(f'"{t}"*' for t in fts_tokens(raw))

def identifierish(q):
    t = q.strip()
    if not t:
        return False
    has_sep = any(s in t for s in ("/", "::", "_", "."))
    chars = [c for c in t if c.isalnum()]
    if not chars:
        return has_sep
    has_upper = any(c.isupper() for c in chars)
    has_lower = any(c.islower() for c in chars)
    mixed_case = has_upper and has_lower
    screaming = not any(c.islower() for c in chars)
    camel = any(c.isupper() and i > 0 and (t[i-1].islower() or t[i-1].isnumeric()) for i, c in enumerate(t))
    digit_in_word = any(c.isnumeric() for c in t) and len(t.split()) <= 2
    return has_sep or camel or mixed_case or (screaming and len(t) <= 40) or digit_in_word

def chunk_all():
    """egr-like chunker (blank-line split, 2000-char cap, <=60 lines not modeled)."""
    chunks = []
    for root, _, files in sorted(os.walk(CORPUS)):
        for name in sorted(files):
            p = os.path.join(root, name)
            try:
                text = open(p, encoding="utf-8", errors="strict").read()
            except Exception:
                continue
            paras = re.split(r"\n\s*\n", text)
            cur = ""
            for para in paras:
                q = para
                while len(q) > 2000:
                    cut = q.rfind("\n", 0, 2000)
                    cut = cut if cut > 1000 else 2000
                    piece, q = q[:cut], q[cut:].lstrip("\n")
                    if len(cur) + len(piece) + 2 > 2000 and cur:
                        chunks.append((p, cur.strip())); cur = ""
                    cur = (cur + "\n\n" + piece) if cur else piece
                if cur and len(cur) + len(q) + 2 > 2000:
                    chunks.append((p, cur.strip())); cur = q
                else:
                    cur = (cur + "\n\n" + q) if cur else q
            if cur.strip():
                chunks.append((p, cur.strip()))
    return chunks

def slice_words(body, n=SLICE_WORDS):
    return " ".join(body.split()[:n])

def potion_leg_unused(chunks, query):
    """unused inline path (bodies cached instead)"""
    d = f"{EGR}/models/potion"
    from tokenizers import Tokenizer
    sess = og_session(f"{d}/model_int8.onnx")
    tok = Tokenizer.from_file(f"{d}/tok_onnx.json")
    import tokenizers
    tok.no_truncation()  # with_truncation(None): linear attn has no length cap
    qv = None
    def embed(texts, is_query=False):
        encs = tok.encode_batch(list(texts)) if not is_query else [tok.encode(texts[0])]
        out = []
        B = 64
        for i in range(0, len(encs), B):
            page = encs[i:i+B]
            maxlen = max(len(e.ids) for e in page)
            ids = np.zeros((len(page), maxlen), dtype=np.int64)
            mask = np.zeros((len(page), maxlen), dtype=np.int64)
            for r, e in enumerate(page):
                ids[r, :len(e.ids)] = e.ids
                mask[r, :len(e.ids)] = 1
            emb = sess.run(["embeddings"], {"input_ids": ids, "attention_mask": mask})[0]
            out.extend(emb)
        return out
    qvec = embed([query], is_query=True)[0]
    qvec = l2(np.asarray(qvec, dtype=np.float32))
    # batches of 64 across all chunks
    texts = [c[1] for c in chunks]
    scores = []
    for i in range(0, len(texts), 64):
        page = texts[i:i+64]
        embs = embed(page)
        for e in embs:
            e = np.asarray(e, dtype=np.float32)
            scores.append(float(np.dot(e, qvec)))
    return scores

def run():
    chunks = chunk_all()
    # quick's plan: identifier-ish => static 15 + bm25 10; else static 25 + bm25 0
    qs = []
    with open(QUERIES) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[2]:
                targets = parts[3].split("|") if len(parts) > 3 and parts[3] else []
                qs.append({"query": parts[2], "targets": targets})
    # transient FTS over all chunks (once)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
    db.executemany("INSERT INTO t(body) VALUES (?)", [(c[1],) for c in chunks])
    n_static = len(chunks)
    # embed all chunks once with potion (expensive; do it once for ALL queries)
    # potion embeds chunk bodies once (query-independent) below
    d = f"{EGR}/models/potion"
    from tokenizers import Tokenizer
    sess = og_session(f"{d}/model_int8.onnx")
    tok = Tokenizer.from_file(f"{d}/tok_onnx.json")
    tok.no_truncation()
    def embed_bodies(texts):
        encs = tok.encode_batch(list(texts))
        out = []
        for i in range(0, len(encs), 64):
            page = encs[i:i+64]
            maxlen = max(len(e.ids) for e in page)
            ids = np.zeros((len(page), maxlen), dtype=np.int64)
            mask = np.zeros((len(page), maxlen), dtype=np.int64)
            for r, e in enumerate(page):
                ids[r, :len(e.ids)] = e.ids; mask[r, :len(e.ids)] = 1
            emb = sess.run(["embeddings"], {"input_ids": ids, "attention_mask": mask})[0]
            out.append(emb)
        return np.vstack(out)
    print("embedding", n_static, "chunk bodies...")
    body_vecs = embed_bodies([c[1] for c in chunks])
    body_vecs = body_vecs / np.maximum(np.linalg.norm(body_vecs, axis=1, keepdims=True), 1e-9)

    pools = []
    for q in qs:
        qtext = q["query"]
        ident = identifierish(qtext)
        depth = 15 if ident else 25
        quota = 10 if ident else 0
        # query vec
        qe = tok.encode(qtext)
        maxlen = len(qe.ids)
        ids = np.zeros((1, maxlen), dtype=np.int64); mask = np.ones((1, maxlen), dtype=np.int64)
        ids[0] = qe.ids
        qv = sess.run(["embeddings"], {"input_ids": ids, "attention_mask": mask})[0][0]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-9)
        cos = body_vecs @ qv
        static_top = [int(i) for i in np.argsort(-cos)[:depth]]
        bm25_top = []
        if quota:
            fq = fts_query(qtext)
            if fq:
                try:
                    rows = db.execute("SELECT rowid-1, bm25(t) FROM t WHERE t MATCH ? ORDER BY bm25(t) LIMIT ?", (fq, quota)).fetchall()
                    bm25_top = [r[0] for r in rows]
                except sqlite3.OperationalError:
                    bm25_top = []
        bm25_top = [int(i) for i in bm25_top]
        seen = set(static_top)
        union = list(static_top)
        for i in bm25_top:
            if i not in seen and len(union) < UNION_CAP:
                seen.add(i); union.append(i)
        pools.append({"query": qtext, "targets": q["targets"], "union": union,
                      "static_top": static_top, "bm25_top": bm25_top})
        # does the union contain the expected file?
        rel = [i for i, c in enumerate(chunks) if os.path.basename(c[0]) in q["targets"]]
        pools[-1]["rel_in_union"] = sorted(set(rel) & set(union))
    with open(f"{PROBE}/results/eval-gate/probe_pools.json", "w") as f:
        json.dump(pools, f)
    with open(f"{PROBE}/results/eval-gate/probe_chunks.json", "w") as f:
        json.dump([{"path": c[0], "body": c[1]} for c in chunks], f)
    n_in = sum(1 for p in pools if p["rel_in_union"])
    print(f"probe: {len(pools)} queries, expected chunk in union for {n_in}/{len(pools)}")

    # --- rerank the SAME unions with --model ---
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["f2llm", "e17", "e32"])
    a, _ = ap.parse_known_args()
    from rerank_run import F2llm, Ettin
    m = F2llm() if a.model == "f2llm" else Ettin("m17" if a.model == "e17" else "m32")
    out = []
    for p in pools:
        union = p["union"]
        texts = [slice_words(chunks[i][1]) for i in union]
        names = [os.path.basename(chunks[i][0]) for i in union]
        if a.model == "f2llm":
            scores = m.score(p["query"], texts, names)
        else:
            scores = m.score(p["query"], texts)
        order = np.argsort(-scores)
        relset = set(p["rel_in_union"])
        best_rank = None
        for rank_pos, i in enumerate(order, 1):
            if union[i] in relset:
                best_rank = rank_pos; break
        out.append({"query": p["query"], "targets": p["targets"], "best_rank": best_rank,
                    "n_union": len(union), "n_rel": len(p["rel_in_union"])})
    with open(f"{PROBE}/results/eval-gate/ranks_{a.model}_probe.json", "w") as f:
        json.dump(out, f)
    hit1 = sum(1 for o in out if o["best_rank"] == 1)
    hit3 = sum(1 for o in out if o["best_rank"] and o["best_rank"] <= 3)
    print(f"{a.model} probe: top1 {hit1}/{len(out)}, top3 {hit3}/{len(out)}")

run()
