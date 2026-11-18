#!/usr/bin/env python3
"""f2llm-80m-q8 judge, replicating `egr`'s backend exactly (src/f2llm.rs).

Ceremony (src/ceremony.rs, defaults EGR_DOC_TITLE=file, EGR_QUERY_TASK=code retrieval):
  query    -> "Instruct: code retrieval\\nQuery: {q}"
  document -> "title: {basename} | text: {body}"
Pooling: LAST-token pooling at the LAST REAL token
(`1_Pooling/config.json: pooling_mode_lasttoken: true`; `[row, len-1]`, NEVER
`[row, S-1]`, which is padding). Then L2 normalize; score = cosine.

Three graph inputs (input_ids, attention_mask, position_ids), and the attention
budget is `rows * max_len^2 <= 1e6` with length-sorted sub-batches — egr's
EGR_ATTENTION_UNITS default. Replicated so Arm A is comparable to the committed
`ranks_f2llm_probe.json`, which this file's `score()` reproduces.
"""
import numpy as np
import onnxruntime as ort

ATTENTION_UNITS = 1_000_000
F2LLM_MAX_TOKENS = 2048  # egr default --max-tokens


def og_session(path, intra=6):
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def sub_batches(enc, budget=ATTENTION_UNITS):
    order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while (
            j < len(order)
            and (j - i + 1) * max(len(enc[k].ids) for k in order[i:j + 1]) ** 2 <= budget
        ):
            j += 1
        out.append(order[i:j])
        i = j
    return out


def l2(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class F2llm:
    def __init__(self, model_dir, intra=6):
        self.sess = og_session(f"{model_dir}/model_int8.onnx", intra)
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.out = self.sess.get_outputs()[0].name

    def embed(self, texts):
        enc = self.tok.encode_batch(list(texts))
        out = [np.zeros(0, dtype=np.float32) for _ in enc]
        for rows in sub_batches(enc):
            maxlen = max(len(enc[k].ids) for k in rows)
            ids = np.zeros((len(rows), maxlen), dtype=np.int64)
            mask = np.zeros((len(rows), maxlen), dtype=np.int64)
            for r, k in enumerate(rows):
                e = enc[k]
                ids[r, : len(e.ids)] = e.ids
                mask[r, : len(e.attention_mask)] = e.attention_mask
            feed = {"input_ids": ids, "attention_mask": mask}
            if "position_ids" in self.inputs:
                feed["position_ids"] = np.tile(
                    np.arange(maxlen, dtype=np.int64), (len(rows), 1)
                )
            lh = np.asarray(self.sess.run([self.out], feed)[0], dtype=np.float32)
            for r, k in enumerate(rows):
                last = len(enc[k].ids) - 1  # last REAL token (f2llm.rs §2.5)
                out[k] = l2(lh[r, last, :])
        return out

    def query_vec(self, query):
        return self.embed([f"Instruct: code retrieval\nQuery: {query}"])[0]

    def score_docs(self, qv, docs, names):
        """Cosine of qv against every doc, in input order."""
        vecs = self.embed([f"title: {n} | text: {d}" for n, d in zip(names, docs)])
        return np.array([float(np.dot(v, qv)) for v in vecs], dtype=np.float64)
