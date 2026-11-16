#!/usr/bin/env python
"""Native-context variant of bigate_lib.py — SAME classes, SAME ceremony, SAME
pooling, SAME metrics. The ONLY change is the truncation ceiling:

  Bekko  : MAX_TOK 2048 -> 8192 (bekko's real context; ModernBERT-384)
  F2llm  : MAX_TOK 2048 (UNCHANGED — f2llm's natural max, and the committed
           f2llm CoREB numbers are reused, so f2llm must not move)

Why this file exists: the committed gate (bench/bekko-embedding-v1/gate-results,
commit ac44e74) truncated BOTH models at 2048, a ceiling chosen for f2llm's
benefit. bekko's LongEmbed strength is long documents, so the question "did the
ceiling handicap bekko?" is only answerable by lifting it on bekko alone.

Measured sizing (native-ctx/census_len.json, bekko tokenizer): CoREB v2603
corpus max doc = 3188 tokens, p99 = 2352, only 2.24% of docs exceed 2048 and
0.96% of all corpus tokens are lost to the ceiling. So 8192 is deliberately
above the corpus max: this run is *untruncated for every doc*, and the sub-batch
plan is identical in shape to the 2048 run (a 3188-token row is batch-size 1
under ATTENTION_UNITS=1e6 either way, since 2048^2 already exceeds the budget).

Everything below is copied verbatim from bigate_lib.py except the tok ceiling,
so a difference in the numbers cannot come from ceremony or pooling.
"""
import math
import resource

import numpy as np

EGR = "/media/ray/data/maintainance/basic-RE/egr"
ATTENTION_UNITS = 1_000_000  # egr's EGR_ATTENTION_UNITS default
MAX_TOK_BEKKO = 8192          # bekko native context (was 2048 in the gate)
MAX_TOK_F2LLM = 2048          # f2llm natural max — unchanged on purpose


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


class BekkoNative:
    """Bekko at native context (8192). Ceremony identity, mean pooling."""
    name = "bekko_native"
    max_tok = MAX_TOK_BEKKO

    def __init__(self):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(f"{EGR}/models/bekko-a25m/tokenizer.json")
        self.tok.enable_truncation(max_length=self.max_tok)
        self.sess = og_session(f"{EGR}/models/bekko-a25m/model.onnx")
        self.out = self.sess.get_outputs()[0].name  # last_hidden_state

    def ceremony_query(self, q):
        return q

    def ceremony_doc(self, name, body):
        return body

    def tok_len(self, text):
        return len(self.tok.encode(text).ids)

    def embed(self, texts, label="", log_every=100, log=None):
        toks = [self.tok.encode(t).ids for t in texts]
        lens = [len(t) for t in toks]
        plan = sub_batches(lens)
        msg = (f"[{label}] {len(texts)} texts, tok max={max(lens)} p50~"
               f"{sorted(lens)[len(lens)//2]}, {len(plan)} sub-batches, "
               f"largest={max(len(b) for b in plan)} rows")
        print(msg, file=log or __import__("sys").stderr, flush=True)
        out = [None] * len(toks)
        done = 0
        for bi, rows in enumerate(plan):
            ids, mask = pad([toks[k] for k in rows])
            lh = self.sess.run([self.out], {"input_ids": ids, "attention_mask": mask})[0]
            m = mask[..., None].astype(np.float32)
            pooled = (lh * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            pooled = l2(pooled)
            for r, k in enumerate(rows):
                out[k] = pooled[r]
            done += len(rows)
            # progress every ~100 docs, and always for a singleton long row so a
            # wedged 8k attention block is visible rather than silent
            if done % log_every < len(rows) or (len(rows) == 1 and ids.shape[1] > 2048):
                print(f"  [{label}] {done}/{len(texts)} sub-batch {bi+1}/{len(plan)} "
                      f"rows={len(rows)} seqlen={ids.shape[1]} RSS {rss_mb():.1f} MB",
                      file=log or __import__("sys").stderr, flush=True)
        return np.array(out, dtype=np.float32)


class F2llmNative:
    """Unchanged from the gate: f2llm truncates at its natural 2048."""
    name = "f2llm_native"
    max_tok = MAX_TOK_F2LLM

    def __init__(self):
        from tokenizers import Tokenizer
        d = f"{EGR}/models/f2llm80"
        self.tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        self.tok.enable_truncation(max_length=self.max_tok)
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


def make_native(name):
    return BekkoNative() if name == "bekko" else F2llmNative()


# ---- metrics: imported verbatim from the gate's bigate_lib so the arithmetic
# ---- that produces rec@10 / nDCG cannot drift between the two runs ----
def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - w) / d, (c + w) / d]


def pool_a_records(path):
    import json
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
