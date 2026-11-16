#!/usr/bin/env python
"""Shared bi-encoder probe library for the bekko-vs-f2llm accuracy gate.

ONE model per process (AGENTS.md OOM rule). Two encoders, same interface:
  Bekko  : ModernBERT-384, mean pooling over tokens, ZERO ceremony, cosine.
  F2llm  : egr's shipped backend, ceremony replicated verbatim from
           src/f2llm.rs (query 'Instruct: code retrieval\\nQuery: {q}',
           doc 'title: {name} | text: {body}'), last-token pooling, cosine.

Both truncate to MAX_TOK=2048 (f2llm's natural max; also bounds bekko's
quadratic ONNX attention, see bench/bekko-embedding-v1/REPORT.md). Embedding a
candidate list is done ONCE per candidate (the bi-encoder property: query is
embedded once, candidates once, rank by dot product).
"""
import json
import math
import resource

import numpy as np

EGR = "/media/ray/data/maintainance/basic-RE/egr"
ATTENTION_UNITS = 1_000_000  # egr's EGR_ATTENTION_UNITS default
MAX_TOK = 2048


def rss_mb():
    # ru_maxrss is KB on Linux; this is the process PEAK.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def og_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def sub_batches(lens, budget=ATTENTION_UNITS):
    """egr's rule: sort by length, split so rows x max_len^2 <= budget."""
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * max(lens[k] for k in order[i:j + 1]) ** 2 <= budget:
            j += 1
        out.append(order[i:j])
        i = j
    return out


def pad(tok_rows):
    L = max(len(t) for t in tok_rows)
    ids = np.zeros((len(tok_rows), L), dtype=np.int64)
    mask = np.zeros((len(tok_rows), L), dtype=np.int64)
    for r, t in enumerate(tok_rows):
        ids[r, :len(t)] = t
        mask[r, :len(t)] = 1
    return ids, mask


def l2(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-12, None)


class Bekko:
    name = "bekko"

    def __init__(self):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(f"{EGR}/models/bekko-a25m/tokenizer.json")
        self.tok.enable_truncation(max_length=MAX_TOK)
        self.sess = og_session(f"{EGR}/models/bekko-a25m/model.onnx")
        self.out = self.sess.get_outputs()[0].name  # last_hidden_state

    # ceremony: EMPTY strings (1_Pooling include_prompt true, prompts "")
    def ceremony_query(self, q):
        return q

    def ceremony_doc(self, name, body):
        return body

    def embed(self, texts):
        toks = [self.tok.encode(t).ids for t in texts]
        out = [None] * len(toks)
        for rows in sub_batches([len(t) for t in toks]):
            ids, mask = pad([toks[k] for k in rows])
            lh = self.sess.run([self.out], {"input_ids": ids, "attention_mask": mask})[0]
            m = mask[..., None].astype(np.float32)
            pooled = (lh * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            pooled = l2(pooled)
            for r, k in enumerate(rows):
                out[k] = pooled[r]
        return np.array(out, dtype=np.float32)


class F2llm:
    name = "f2llm"

    def __init__(self):
        from tokenizers import Tokenizer
        d = f"{EGR}/models/f2llm80"
        self.tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        self.tok.enable_truncation(max_length=MAX_TOK)
        self.sess = og_session(f"{d}/model_int8.onnx")
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.out = self.sess.get_outputs()[0].name

    def ceremony_query(self, q):
        return f"Instruct: code retrieval\nQuery: {q}"

    def ceremony_doc(self, name, body):
        return f"title: {name} | text: {body}"

    def embed(self, texts):
        toks = [self.tok.encode(t).ids for t in texts]
        out = [None] * len(toks)
        for rows in sub_batches([len(t) for t in toks]):
            ids, mask = pad([toks[k] for k in rows])
            feed = {"input_ids": ids, "attention_mask": mask}
            if "position_ids" in self.inputs:
                feed["position_ids"] = np.tile(np.arange(ids.shape[1], dtype=np.int64), (ids.shape[0], 1))
            lh = self.sess.run([self.out], feed)[0]
            for r, k in enumerate(rows):
                last = len(toks[k]) - 1  # last REAL token, not pad (f2llm.rs §2.5)
                out[k] = lh[r, last, :]
        return l2(np.array(out, dtype=np.float32))


def make(name):
    return Bekko() if name == "bekko" else F2llm()


# ---- metrics (identical definitions to bench/ettin-reranker/metrics_fixed.py,
# ---- re-imported by bench/hs-rerank-1/metrics_hs1.py) ----
def wilson(k, n, z=1.959963984540054):
    """Same Wilson 95 interval definition as metrics_fixed.py / metrics_hs1.py."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - w) / d, (c + w) / d]


def pool_a_records(path):
    r = json.load(open(path))
    out = []
    for rec in r:
        if "pool_a" in rec:
            pa = rec["pool_a"]
            if isinstance(pa, dict):
                out.append(None if pa.get("rel_absent") else pa.get("rank"))
            else:
                out.append(pa)
        else:
            out.append(rec.get("best_rank"))
    return out


def metrics(ranks):
    n_total = len(ranks)
    scored = [x for x in ranks if x is not None]
    n = len(scored)
    if n == 0:
        return {"n": 0, "n_total": n_total, "r1": 0.0, "r3": 0.0, "r10": 0.0, "mrr": 0.0,
                "ci10": [0.0, 1.0], "n_scored": 0, "hits10": 0}
    r1 = sum(1 for x in scored if x <= 1) / n
    r3 = sum(1 for x in scored if x <= 3) / n
    r10 = sum(1 for x in scored if x <= 10) / n
    mrr = sum(1.0 / x for x in scored) / n
    k10 = sum(1 for x in scored if x <= 10)
    return {"n": n, "n_total": n_total, "r1": r1, "r3": r3, "r10": r10, "mrr": mrr,
            "ci10": wilson(k10, n), "n_scored": n, "hits10": k10}
