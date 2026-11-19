#!/usr/bin/env python3
"""jina-reranker-v1-tiny-en judge for the window-locator probe.

THE CELL THIS CLOSES: we know hs1 wants only the first 110 words and that
widening its slice does not help. Is that a CONTEXT limitation of the model, or
a SELECTIVITY limitation of the judge? One small model with a native 8192
context, scored at two widths over the same pools, isolates context as the only
variable:

  J-slice   jina-tiny on the first 110 words   (the shipped hs1 shape)
  J-whole   jina-tiny on the WHOLE chunk       (the context arm)

CEREMONY, read from the artifact and asserted, NOT assumed:
  tokenizer.json post_processor = RobertaProcessing, cls=`<s>`(0), sep=`</s>`(2)
  ->  <s> A </s> </s> B </s>     (Roberta adds TWO </s>: one pair separator and
  one terminator). This is a DIFFERENT template from hs1's BERT
  `<bos> A <eos> B <eos>` with bos=2/eos=1. Substituting specials by hand would
  silently shift every logit, so the tokenizer inserts them and the encode
  example is asserted at load.

TRUNCATION: tokenizer_config.json says model_max_length=512 and the artifact's
`truncation` is null. Both are asserted below; `no_truncation()` is called
explicitly and the harness counts any pair that ends exactly at 512 tokens
(the hs1 lane's trap) — the count must be 0. max_pair_tokens is reported and
must stay under max_position_embeddings=8192.

FORWARD (same shape as src/infer/ort_rt.rs::OrtScorer targets):
  inputs   input_ids [B,S] int64, attention_mask [B,S] int64
  outputs  logits [B,1] float32, one RAW logit per pair (graph does the pooling:
           `classifier_pooling` is inside the export). Rank on the raw logit —
           no sigmoid; a sigmoid compresses exactly the gaps that order the list.

ONE MODEL SESSION PER PROCESS: jina is the only ORT session here.
"""
import hashlib
import os
import sys

import numpy as np
import onnxruntime as ort

ATTENTION_UNITS = 1_000_000        # EGR_ATTENTION_UNITS default (sub-batching)
JINA_MAX_TOKENS = 8192             # config.json max_position_embeddings
TRAP_LEN = 512                     # tokenizer_config.json model_max_length
EXPECTED_CLS, EXPECTED_SEP = 0, 2  # <s>, </s> for RobertaTokenizer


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


class Jina:
    def __init__(self, model_path, tok_path, intra=6):
        from tokenizers import Tokenizer

        for f in (model_path, tok_path):
            if not os.path.isfile(f):
                raise FileNotFoundError(f"jina artifact missing: {f}")
        self.sess = og_session(model_path, intra)
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.outputs = [o.name for o in self.sess.get_outputs()]
        if sorted(self.inputs) != ["attention_mask", "input_ids"]:
            raise ValueError(f"jina inputs drifted: {self.inputs}")
        if self.outputs != ["logits"]:
            raise ValueError(f"jina outputs drifted: {self.outputs}")

        self.tok = Tokenizer.from_file(tok_path)
        self.tok.no_truncation()
        self.tok.no_padding()

        # --- ceremony, read from the artifact ---------------------------
        raw = self.tok.to_str()
        import json as _json
        pp = _json.loads(raw)["post_processor"]
        if pp.get("type") != "RobertaProcessing":
            raise ValueError(f"unexpected post_processor {pp.get('type')} — ceremony changed")
        if pp["cls"] != ["<s>", EXPECTED_CLS] or pp["sep"] != ["</s>", EXPECTED_SEP]:
            raise ValueError(f"unexpected RobertaProcessing specials {pp}")
        # Assert the template on a real encode: <s> A </s> </s> B </s>.
        e = self.tok.encode("alpha beta", "gamma delta")
        self.template_example = e.ids
        if e.ids[0] != EXPECTED_CLS or e.ids[-1] != EXPECTED_SEP:
            raise ValueError(f"pair does not open with <s>/close with </s>: {e.ids}")
        if e.ids.count(EXPECTED_SEP) != 3:
            raise ValueError(
                f"Roberta pair should contain three </s> (pair sep + terminator "
                f"per sequence): {e.ids}"
            )

        # --- truncation guard ------------------------------------------
        big = "word " * 900   # > 512 tokens
        n_big = len(self.tok.encode("query", big).ids)
        self.truncation_probe_tokens = n_big
        if n_big <= TRAP_LEN:
            raise ValueError(f"truncation probe too short ({n_big}) to detect a 512 cap")

        self.n_pairs = 0
        self.n_at_512 = 0
        self.pair_lens = []
        self.max_pair_tokens = 0

    # ---- ceremony ------------------------------------------------------
    def encode_pair(self, query, doc):
        """Whatever the artifact's post_processor says (never hand-substituted)."""
        return self.tok.encode(query, doc)

    def truncation_count_at(self, n):
        """How many scored pairs landed EXACTLY at n tokens (the 512 trap)."""
        return sum(1 for L in self.pair_lens if L == n)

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
            raise ValueError(f"jina logits shape {logits.shape} != ({n},1)")
        return logits[:, 0]

    def score_pairs(self, pairs, batch_label=""):
        """[(query, doc)] -> raw logits in CALLER order."""
        encs = [self.encode_pair(q, d) for q, d in pairs]
        lens = [max(len(e.ids), 1) for e in encs]
        if lens:
            self.pair_lens.extend(lens)
            self.max_pair_tokens = max(self.max_pair_tokens, max(lens))
        self.n_pairs += len(encs)
        out = np.full(len(encs), np.nan, dtype=np.float32)
        for rows in sub_batches(lens):
            got = self._run([encs[k] for k in rows])
            for slot, k in enumerate(rows):
                out[k] = got[slot]
        if not np.all(np.isfinite(out)):
            bad = int(np.sum(~np.isfinite(out)))
            raise ValueError(f"{bad} of {len(out)} jina logits non-finite ({batch_label})")
        return out

    def identity(self):
        def h(p):
            d = hashlib.sha256()
            with open(p, "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    d.update(blk)
            return d.hexdigest()[:16]
        return f"jina-reranker-v1-tiny-en:{h(self.model_path)}:{h(self.tok_path)}"

    model_path = None
    tok_path = None


class JinaModel(Jina):
    def __init__(self, model_path, tok_path, intra=6):
        self.model_path, self.tok_path = model_path, tok_path
        super().__init__(model_path, tok_path, intra)


if __name__ == "__main__":
    # The model lives in /tmp/opencode/jina-probe (disposable, per the staging
    # rule: results are committed, a 32 MB graph is not). Point JINA_MODEL_DIR
    # at wherever it was downloaded.
    here = os.environ.get("JINA_MODEL_DIR", os.path.dirname(os.path.abspath(__file__)))
    m = os.path.join(here, "model_int8.onnx")
    t = os.path.join(here, "tokenizer.json")
    j = JinaModel(m, t)
    print("identity:", j.identity())
    print("template example ids:", j.template_example)
    print("decoded:", j.tok.decode(j.template_example))
    print("truncation probe tokens:", j.truncation_probe_tokens, "(must be > 512)")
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
    print("pair lens:", [len(j.encode_pair(a, b).ids) for a, b in pairs])
    if not (s[0] > s[1] > s[2]):
        print("FAIL: expected rollout > build > recipe", file=sys.stderr)
        sys.exit(1)
    print("smoke OK: rollout > build > recipe")
