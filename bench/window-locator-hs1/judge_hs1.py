#!/usr/bin/env python3
"""hs1 (`hs-rerank-1`) judge for the window-locator probe — a REPLICA of
`src/judge.rs` + `src/infer/ort_rt.rs::OrtScorer`.

Everything here is transcribed from the shipped Rust, and the transcription is
asserted at load time wherever it can be:

  CEREMONY (src/ceremony.rs `Kind::Judge`, `pair()`)
    The whole ceremony is "a pair, no prefixes". The tokenizer's own
    `TemplateProcessing` inserts the separators:
        <bos> A <eos> B <eos>      (bos=2, eos=1)
    Verified at runtime: `encode_pair("alpha beta","gamma delta").ids ==
    [2, 12603, 18820, 1, 34959, 19817, 1]`. NO `query:`/`document:`/`title:`
    prefix is added — a prefix would land INSIDE sequence A or B and be scored
    as content.

  FORWARD (src/infer/ort_rt.rs `OrtScorer::score`)
    inputs   input_ids [B, S] int64, attention_mask [B, S] int64
    outputs  logits [B, 1] float32, one RAW logit per pair
    No position_ids (ModernBERT `sans_pos`; the export declares no such input).
    No pooling in Rust — `classifier_pooling: cls` happens inside the graph.
    Rank on the raw logit: NO sigmoid. A sigmoid compresses exactly the gaps
    that do the ordering, and the shipped code never applies one.

  BUDGET (src/infer/score_all)
    Length-sorted sub-batches under `rows * max_len^2 <= EGR_ATTENTION_UNITS`
    (default 1e6), results restored to caller order.

  TRUNCATION (src/limits.rs, hs1 ceiling)
    Ceiling is `max_position_embeddings: 8192`. It is set on the tokenizer, and
    `max_pair_tokens` is reported so the report can state how far the widest
    pair actually got. Nothing in this probe should approach it: a 220-word
    window is ~560 tokens.

ONE MODEL SESSION PER PROCESS: this file loads hs1 only. Potion is a numpy
table with no ORT session (potion_static.py), so anchor+hs1 coexist; f2llm is
never loaded here — Arm A is reused from disk.
"""
import os
import sys

import numpy as np
import onnxruntime as ort

ATTENTION_UNITS = 1_000_000     # EGR_ATTENTION_UNITS default
HS1_MAX_TOKENS = 8192           # models/hs-rerank-1/config.json max_position_embeddings
EXPECTED_BOS, EXPECTED_EOS = 2, 1


def og_session(path, intra=6):
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def sub_batches(lens, budget=ATTENTION_UNITS):
    """Length-sorted, attention-budgeted sub-batches (src/infer/score_all)."""
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    out, i = [], 0
    while i < len(order):
        j, batch_max = i + 1, max(lens[order[i]], 1)
        while j < len(order):
            cand = max(batch_max, lens[order[j]])
            if (j - i + 1) * cand * cand > budget:
                break
            batch_max = cand
            j += 1
        out.append(order[i:j])
        i = j
    return out


class Hs1:
    def __init__(self, model_dir, intra=6):
        from tokenizers import Tokenizer

        self.model_dir = model_dir
        onnx = f"{model_dir}/model.onnx"
        data = f"{model_dir}/model.onnx.data"
        tok = f"{model_dir}/tokenizer.json"
        for f in (onnx, data, tok):
            if not os.path.isfile(f):
                raise FileNotFoundError(
                    f"hs1 artifact missing: {f} — stage models/hs-rerank-1/"
                )
        self.sess = og_session(onnx, intra)
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.outputs = [o.name for o in self.sess.get_outputs()]
        # Assert the export is the one src/infer/ort_rt.rs::OrtScorer targets.
        if sorted(self.inputs) != ["attention_mask", "input_ids"]:
            raise ValueError(f"hs1 inputs drifted: {self.inputs} (expected input_ids+attention_mask)")
        if self.outputs != ["logits"]:
            raise ValueError(f"hs1 outputs drifted: {self.outputs} (expected ['logits'])")

        self.tok = Tokenizer.from_file(tok)
        self.tok.no_truncation()
        self.tok.no_padding()
        # Pair template assertion: this is the one place a wrong ceremony would
        # be silent (it would still produce a plausible logit).
        e = self.tok.encode("alpha beta", "gamma delta")
        if e.ids != [EXPECTED_BOS, 12603, 18820, EXPECTED_EOS, 34959, 19817, EXPECTED_EOS]:
            raise ValueError(
                "hs1 pair template is not <bos> A <eos> B <eos> with bos=2/eos=1: "
                f"{e.ids} — ceremony.rs Kind::Judge says the tokenizer inserts it"
            )
        self.n_pairs = 0
        self.max_pair_tokens = 0

    # ---- ceremony ------------------------------------------------------
    def encode_pair(self, query, doc):
        """The judge ceremony: a raw pair, separators supplied by the template."""
        return self.tok.encode(query, doc)

    # ---- forward -------------------------------------------------------
    def _run(self, encs):
        n = len(encs)
        maxlen = max((len(e.ids) for e in encs), default=1) or 1
        ids = np.zeros((n, maxlen), dtype=np.int64)
        mask = np.zeros((n, maxlen), dtype=np.int64)
        for r, e in enumerate(encs):
            k = len(e.ids)
            ids[r, :k] = e.ids
            mask[r, :k] = e.attention_mask
        logits = np.asarray(
            self.sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0],
            dtype=np.float32,
        )
        if logits.shape != (n, 1):
            raise ValueError(
                f"hs1 logits shape {logits.shape} != ({n}, 1) — a pair scorer emits "
                "one logit per pair (ort_rt.rs asserts the same)"
            )
        return logits[:, 0]

    def score_pairs(self, pairs, batch_label=""):
        """[(query, doc)] -> raw logits in CALLER order."""
        encs = [self.encode_pair(q, d) for q, d in pairs]
        lens = [max(len(e.ids), 1) for e in encs]
        if lens:
            self.max_pair_tokens = max(self.max_pair_tokens, max(lens))
        self.n_pairs += len(encs)
        out = np.full(len(encs), np.nan, dtype=np.float32)
        for rows in sub_batches(lens):
            got = self._run([encs[k] for k in rows])
            for slot, k in enumerate(rows):
                out[k] = got[slot]
        if not np.all(np.isfinite(out)):
            bad = int(np.sum(~np.isfinite(out)))
            raise ValueError(f"{bad} of {len(out)} hs1 logits are non-finite ({batch_label})")
        return out

    def identity(self):
        """sha256 prefixes of graph + tokenizer, the same two files src/judge.rs
        hashes for `model_id`. Reported so the numbers name their artifacts."""
        import hashlib

        def h(p):
            d = hashlib.sha256()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    d.update(blk)
            return d.hexdigest()[:16]

        return (
            "hs-rerank-1:"
            f"{h(self.model_dir + '/model.onnx')}:"
            f"{h(self.model_dir + '/tokenizer.json')}"
        )


if __name__ == "__main__":
    egr = "/media/ray/data/maintainance/basic-RE/egr"
    j = Hs1(f"{egr}/models/hs-rerank-1")
    print("identity:", j.identity())
    pairs = [
        ("after uploading, how do we know the change took effect",
         "kubectl rollout status deployment/app --timeout=120s"),
        ("after uploading, how do we know the change took effect",
         "docker build -t app . && docker push registry/app"),
        ("after uploading, how do we know the change took effect",
         "a recipe for mushroom risotto with parmesan"),
    ]
    s = j.score_pairs(pairs, "smoke")
    print("logits:", " ".join(f"{v:+.4f}" for v in s))
    print("max_pair_tokens:", j.max_pair_tokens)
    if not (s[0] > s[1] > s[2]):
        print("FAIL: expected rollout > build > recipe", file=sys.stderr)
        sys.exit(1)
    if not all(v < 0 for v in s):
        print("FAIL: raw logits should be negative here (a sigmoid leaked?)", file=sys.stderr)
        sys.exit(1)
    print("smoke OK: rollout > build > recipe, raw (negative) logits")
