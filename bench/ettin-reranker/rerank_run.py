#!/usr/bin/env python
"""Run one reranker over eval pools (+ optional probe stratum). ONE model per process.

Usage: rerank_run.py --model f2llm|e17|e32 --datasets cosqa,csn_py [--probe]

Outputs: results/eval-gate/ranks_<model>_<dataset>.json and, with --probe,
results/eval-gate/ranks_<model>_probe.json (written incrementally).
"""
import argparse, json, math, os, time
import numpy as np
import onnxruntime as ort

PROBE = "/tmp/opencode/ettin-probe"
EGR = "/media/ray/data/maintainance/basic-RE/egr"
SLICE = 660
ATTENTION_UNITS = 1_000_000  # egr's EGR_ATTENTION_UNITS default
F2LLM_MAX_TOKENS = 2048

def og_session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

def sub_batches(enc, budget=ATTENTION_UNITS):
    """egr's rule: sort by length, split so rows x max_len^2 <= budget."""
    order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * max(len(enc[k].ids) for k in order[i:j+1]) ** 2 <= budget:
            j += 1
        out.append(order[i:j])
        i = j
    return out

def pad(rows, enc):
    maxlen = max(len(enc[k].ids) for k in rows)
    ids = np.zeros((len(rows), maxlen), dtype=np.int64)
    mask = np.zeros((len(rows), maxlen), dtype=np.int64)
    for r, k in enumerate(rows):
        e = enc[k]
        ids[r, :len(e.ids)] = e.ids
        mask[r, :len(e.attention_mask)] = e.attention_mask
    return ids, mask

def l2(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v

class F2llm:
    """egr's f2llm backend, ceremony replicated from src/f2llm.rs:
    query = 'Instruct: code retrieval\\nQuery: {q}' (EGR_QUERY_TASK default),
    doc = 'title: {basename} | text: {slice}' (EGR_DOC_TITLE=file default),
    last-token pooling, L2 normalize, cosine."""
    def __init__(self):
        d = f"{EGR}/models/f2llm80"
        self.sess = og_session(f"{d}/model_int8.onnx")
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.out = self.sess.get_outputs()[0].name

    def embed(self, texts):
        # Python binding: 2nd positional arg is is_pretokenized, NOT
        # add_special_tokens (Rust arg order differs). Default already adds
        # special tokens, matching egr's encode_batch(refs, true).
        enc = self.tok.encode_batch(list(texts))
        out = [None] * len(enc)
        for rows in sub_batches(enc):
            ids, mask = pad(rows, enc)
            feed = {"input_ids": ids, "attention_mask": mask}
            if self.inputs and "position_ids" in self.inputs:
                feed["position_ids"] = np.tile(np.arange(ids.shape[1], dtype=np.int64), (ids.shape[0], 1))
            lh = self.sess.run([self.out], feed)[0]
            for r, k in enumerate(rows):
                last = len(enc[k].ids) - 1  # last REAL token, not pad (f2llm.rs §2.5)
                out[k] = l2(lh[r, last, :])
        return out

    def ceremony_doc(self, name, body):
        return f"title: {name} | text: {body}"

    def ceremony_query(self, q):
        return f"Instruct: code retrieval\nQuery: {q}"

    def score(self, query, docs, names):
        qv = self.embed([self.ceremony_query(query)])[0]
        dvs = self.embed([self.ceremony_doc(n, d) for n, d in zip(names, docs)])
        return np.array([float(np.dot(v, qv)) for v in dvs])

class Ettin:
    """ettin reranker: raw pair (query, doc), backbone ONNX + numpy score head
    (CLS pool -> Dense/GELU -> LayerNorm -> Dense->1), beast fp32."""
    def __init__(self, subdir):
        d = f"{PROBE}/{subdir}"
        self.sess = og_session(f"{d}/model.onnx")
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        self.load_head(d)

    def load_head(self, d):
        def st(path):
            import json as _j
            with open(path, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                hdr = _j.loads(f.read(n))
                out = {}
                for k, meta in hdr.items():
                    if k == "__metadata__":
                        continue
                    a = np.frombuffer(open(path, "rb").read()[8+n+meta["data_offsets"][0]:8+n+meta["data_offsets"][1]], dtype=np.dtype("<f4"))
                    out[k] = a.reshape(meta["shape"])
                return out
        # read safetensors properly
        def st2(path):
            raw = open(path, "rb").read()
            n = int.from_bytes(raw[:8], "little")
            hdr = json.loads(raw[8:8+n])
            out = {}
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                b0, b1 = meta["data_offsets"]
                out[k] = np.frombuffer(raw[8+n+b0:8+n+b1], dtype="<f4").reshape(meta["shape"])
            return out
        self.d2 = st2(f"{d}/2_Dense_model.safetensors")["linear.weight"]
        ln = st2(f"{d}/3_LayerNorm_model.safetensors")
        self.ln_w, self.ln_b = ln["norm.weight"], ln["norm.bias"]
        d4 = st2(f"{d}/4_Dense_model.safetensors")
        self.w4, self.b4 = d4["linear.weight"], d4["linear.bias"]

    def head(self, lh):
        # Linear-then-GELU, matching the sentence-transformers Dense module and
        # the fused ONNX graph (bench/ettin-reranker/FUSED-EXPORT.md): the old
        # `x * 0.5 * (1+erf(x/\u221a2)) @ self.d2.T` bound GELU to the INPUT of
        # the projection (equal precedence, left-assoc), differing from the
        # real head by up to 1.51 in score on probe pairs — large enough to
        # reorder near-tied docs. Fixed 2026-11-15.
        erf = np.vectorize(math.erf)
        x = lh[:, 0, :]
        x = x @ self.d2.T
        x = x * 0.5 * (1.0 + erf(x / math.sqrt(2.0)))
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        x = x * self.ln_w + self.ln_b
        return (x @ self.w4.T + self.b4).ravel()

    def score(self, query, docs, names=None):
        enc = self.tok.encode_batch([(query, d) for d in docs])
        # pair encoding: tokenizers accepts (text_a, text_b) tuples
        out = np.zeros(len(enc), dtype=np.float32)
        for rows in sub_batches(enc):
            ids, mask = pad(rows, enc)
            lh = self.sess.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
            out[rows] = self.head(lh)
        return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["f2llm", "e17", "e32"])
    ap.add_argument("--datasets", default="cosqa,csn_py")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    os.makedirs(f"{PROBE}/results/eval-gate", exist_ok=True)

    if args.model == "f2llm":
        m = F2llm()
    else:
        m = Ettin("m17" if args.model == "e17" else "m32")

    for ds in args.datasets.split(","):
        pools = json.load(open(f"{PROBE}/data/pools_{ds}.json"))
        subset = json.load(open(f"{PROBE}/data/subset_{ds}.json"))
        docs = [r["text"] for r in subset]
        names = [r["_id"] for r in subset]
        out = []
        t0 = time.time()
        for qi, p in enumerate(pools):
            rec = {"query": p["query"], "rel_slot": p["rel_slot"]}
            for pool in ("pool_a", "pool_b"):
                slots = p[pool]
                if p["rel_slot"] not in slots:
                    # BM25 leg missed the relevant doc entirely (its quota is 0 for
                    # NL queries in egr's router too) — no rank, not rank 28.
                    rec[pool] = {"rank": None, "rel_absent": True}
                    continue
                scores = m.score(p["query"], [docs[s] for s in slots], [names[s] for s in slots])
                order = np.argsort(-scores)
                rank = int(np.where(order == slots.index(p["rel_slot"]))[0][0]) + 1
                rec[pool] = {"rank": rank}
            out.append(rec)
            if qi % 50 == 0:
                with open(f"{PROBE}/results/eval-gate/ranks_{args.model}_{ds}.json", "w") as f:
                    json.dump(out, f)
        with open(f"{PROBE}/results/eval-gate/ranks_{args.model}_{ds}.json", "w") as f:
            json.dump(out, f)
        print(f"{args.model}/{ds}: {len(pools)} queries in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
