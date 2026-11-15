#!/usr/bin/env python
"""Cross-check: fused ONNX score head vs rerank_run.py's numpy head (both
post-fix, linear-then-GELU). They must agree to ~1e-6 — the fused graph is the
architectural reference (FUSED-EXPORT.md) and the numpy head is the re-run's
path, so agreement means the re-run uses the correct architecture.

Usage: crosscheck_fused_head.py --fused /tmp/opencode/ettin-17m-fused.onnx \
       --pairs N
"""
import argparse, json, os, sys
import numpy as np
import onnxruntime as ort

EGR = "/media/ray/data/maintainance/basic-RE/egr"
PROBE = "/tmp/opencode/ettin-probe"
sys.path.insert(0, f"{EGR}/bench/ettin-reranker")
from rerank_run import Ettin, og_session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fused", required=True)
    ap.add_argument("--pairs", type=int, default=12)
    a = ap.parse_args()

    np_head = Ettin("m17")
    fs = og_session(a.fused)
    fout = fs.get_outputs()[0].name

    subset = json.load(open(f"{PROBE}/data/subset_cosqa.json"))
    pools = json.load(open(f"{PROBE}/data/pools_cosqa.json"))
    pairs = []
    for p in pools:
        slots = p["pool_a"][:2]  # first two candidates per query
        for s in slots:
            pairs.append((p["query"], subset[s]["text"]))
        if len(pairs) >= a.pairs:
            break
    pairs = pairs[:a.pairs]

    enc = np_head.tok.encode_batch([(q, d) for q, d in pairs])
    maxlen = max(len(e.ids) for e in enc)
    ids = np.zeros((len(enc), maxlen), dtype=np.int64)
    mask = np.zeros((len(enc), maxlen), dtype=np.int64)
    for i, e in enumerate(enc):
        ids[i, :len(e.ids)] = e.ids
        mask[i, :len(e.attention_mask)] = e.attention_mask

    lh = np_head.sess.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
    numpy_scores = np_head.head(lh)
    fused_scores = fs.run([fout], {"input_ids": ids, "attention_mask": mask})[0].ravel()

    diff = np.abs(numpy_scores - fused_scores)
    print(f"pairs={len(pairs)} max_abs_diff={diff.max():.3e} mean_abs_diff={diff.mean():.3e}")
    for i, (n, f) in enumerate(zip(numpy_scores, fused_scores)):
        print(f"  [{i:2d}] numpy={n:+.6f} fused={f:+.6f} diff={abs(n-f):.2e}")
    assert diff.max() < 1e-4, "numpy head does not match fused architecture"
    print("PASS (<1e-4)")


if __name__ == "__main__":
    main()
