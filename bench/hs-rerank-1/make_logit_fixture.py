#!/usr/bin/env python3
"""Bank ORT logits for the hs1 burn gate.

WHY: a cross-encoder's gate is LOGITS, not vectors. The two implementations
that are allowed to disagree are burn and ORT, so the fixture a Rust test needs
is (token ids, attention mask, ORT logit) — no third model, no numpy forward.

Pairs come from the committed probe pools (real queries, real 110-word slices,
the deployment shape) so ranking agreement is measured on pairs the project
actually scores, not on synthetic text. Writes:

  bench/hs-rerank-1/results/hs1_ort_logits.json
    {"model": <onnx sha256 prefix>, "pairs": [{"q":..., "doc":..., "ids":[...],
      "mask":[...], "logit": f}, ...]}

Usage: python3 make_logit_fixture.py [--n 24]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(ROOT, "models", "hs-rerank-1")
POOLS = os.path.join(ROOT, "bench", "window-locator-hs1", "pools.json")
OUT = os.path.join(ROOT, "bench", "hs-rerank-1", "results", "hs1_ort_logits.json")
SLICE_WORDS = 110


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    args = ap.parse_args()

    import onnxruntime as ort
    from tokenizers import Tokenizer

    pools = json.load(open(POOLS))
    chunks = pools["chunks"]  # a LIST; `union` holds INDICES into it
    tok_path = os.path.join(MODEL_DIR, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"), so,
                                providers=["CPUExecutionProvider"])

    # Group by QUERY, with several candidates each: ranking agreement is only
    # meaningful within a query (the order `quick` sorts), so a flat list of
    # one-doc queries would make the metric vacuous.
    groups = []
    for pool in pools["pools"][: args.n]:
        q = pool["query"]
        cands = []
        for idx in pool["union"][:3]:
            doc = " ".join(chunks[idx]["body"].split()[:SLICE_WORDS])
            enc = tok.encode(q, doc)
            ids, mask = enc.ids, enc.attention_mask
            logit = float(sess.run(["logits"], {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.array([mask], dtype=np.int64),
            })[0].reshape(-1)[0])
            cands.append({"ids": ids, "mask": mask, "logit": logit})
        groups.append({"q": q, "candidates": cands})

    with open(os.path.join(MODEL_DIR, "model.onnx"), "rb") as fh:
        graph_sha = hashlib.sha256(fh.read()).hexdigest()[:16]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"model": f"hs-rerank-1:{graph_sha}", "slice_words": SLICE_WORDS,
               "groups": groups}, open(OUT, "w"), indent=1)

    flat = np.array([c["logit"] for g in groups for c in g["candidates"]],
                    dtype=np.float64)
    n = sum(len(g["candidates"]) for g in groups)
    print(f"wrote {OUT}: {len(groups)} queries, {n} pairs, seq len "
          f"{min(len(c['ids']) for g in groups for c in g['candidates'])}.."
          f"{max(len(c['ids']) for g in groups for c in g['candidates'])}")
    print(f"logit range {flat.min():.4f}..{flat.max():.4f} "
          f"(spread {flat.max() - flat.min():.4f})")
    # Within a query, the spread is what ranking agreement actually tests.
    spreads = [max(c["logit"] for c in g["candidates"]) -
               min(c["logit"] for c in g["candidates"]) for g in groups]
    print(f"per-query logit spread: min {min(spreads):.4f} median "
          f"{sorted(spreads)[len(spreads) // 2]:.4f}")
    if min(spreads) < 1e-3:
        print("WARNING: a query's logit spread < 1e-3 — its ranking would be "
              "decided by float noise", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
