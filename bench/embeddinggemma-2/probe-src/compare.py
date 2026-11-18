#!/usr/bin/env python3
"""Compare burn embeddings against an ORT reference.

Reports per-text cosine similarity (the numerics gate), plus the classic
credential-vs-cooking pair similarity that the brief calls out as the shape
check: the retrieval pair should sit far above the distractors.
"""
import sys
import json
import numpy as np


def load(path):
    with open(path) as f:
        d = json.load(f)
    return np.asarray(d["embeddings"], dtype=np.float64)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: compare.py <burn.json> <ort.json>", file=sys.stderr)
        return 2
    burn = load(sys.argv[1])
    ort = load(sys.argv[2])
    if burn.shape != ort.shape:
        print(f"shape mismatch: burn {burn.shape} vs ort {ort.shape}", file=sys.stderr)
        return 1

    bn = burn / np.linalg.norm(burn, axis=1, keepdims=True)
    on = ort / np.linalg.norm(ort, axis=1, keepdims=True)
    coss = (bn * on).sum(axis=1)

    print(f"texts: {len(coss)}  dim: {burn.shape[1]}")
    print("per-text cosine (burn vs ORT):")
    for i, c in enumerate(coss):
        flag = "" if c > 0.999 else ("  <-- BELOW 0.999" if c > 0.99 else "  <-- BELOW 0.99 STOP")
        print(f"  text[{i:2d}]  {c:.6f}{flag}")
    print(f"min {coss.min():.6f}  mean {coss.mean():.6f}  max {coss.max():.6f}")

    # The retrieval-shape sanity check. Texts 0-2 are the credential/rotation
    # cluster and 3+ are the cooking distractor cluster; index 0 vs 1/2 should
    # be high, and 0 vs a cooking text low.
    if len(coss) >= 5:
        cred = bn[0]
        print("\nretrieval shape (burn, cosine from text 0 = 'rotate AWS keys'):")
        for i in range(min(len(bn), 6)):
            sim = float(cred @ bn[i])
            print(f"  text[{i}]  {sim:+.4f}")
        print("retrieval shape (ORT, same):")
        for i in range(min(len(on), 6)):
            sim = float(on[0] @ on[i])
            print(f"  text[{i}]  {sim:+.4f}")

    verdict = "PASS (>0.999)" if coss.min() > 0.999 else (
        "LABEL (0.99-0.999)" if coss.min() > 0.99 else "STOP (<0.99)")
    print(f"\nGATE: {verdict}  (min cosine {coss.min():.6f})")
    return 0 if coss.min() > 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
