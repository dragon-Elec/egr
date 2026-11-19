#!/usr/bin/env python3
"""Generate the numerics-gate reference for the Rust locator.

Produces two TSVs that `src/quick/locator_tests.rs` compares against:

  ref_rows.tsv   100 rows of the dequantized+normalized table, as f32 text
  ref_scores.tsv 10 real (query, chunk) window scores from probe/corpus

The math is EXACTLY the semantics the Rust loader implements and the semantics
`bench/window-locator/potion_static.py` validated against ORT at cosine
1.000000000:

    keep ids where id != 1 (UNK)
    v = (q - 126) * 0.04673713
    normalize with  norm + 1e-32
    score = mean_i max_{j in window} cos(q_i, d_j), 32-token windows, stride 16

Writes f32 values at full precision (`repr`) so the Rust side compares against
the same numbers the python side computed, not a rounded copy.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(EGR, "bench/window-locator"))

POTION = os.path.join(EGR, "models/potion")
OUT = HERE


def main():
    from potion_static import PotionStatic
    from locator_maxsim import MaxSimLocator

    ps = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(ps)
    table = ps.table  # already dequantized (q-126)*scale by PotionStatic

    # ---- ref_rows: 100 deterministic rows, normalized ----
    rng = np.random.default_rng(20261119)
    rows = np.sort(rng.choice(len(table), size=100, replace=False))
    with open(os.path.join(OUT, "ref_rows.tsv"), "w") as f:
        f.write("# id\tcomma-separated 256 f32 values (dequantized, L2-normalized)\n")
        for r in rows:
            v = table[int(r)].astype(np.float32)
            n = np.linalg.norm(v) + np.float32(1e-32)
            v = (v / n).astype(np.float32)
            f.write(f"{int(r)}\t" + ",".join(repr(float(x)) for x in v) + "\n")
    print(f"ref_rows.tsv: {len(rows)} rows, ids {rows[:3]}...", file=sys.stderr)

    # ---- ref_scores: 10 real chunk window scores ----
    pools = json.load(open(os.path.join(EGR, "bench/window-locator-hs1/pools.json")))
    chunks = pools["chunks"]
    picked = []
    # First N queries whose first candidate is long enough to have >1 window.
    for p in pools["pools"]:
        if len(picked) >= 10:
            break
        union = p["union"]
        if not union:
            continue
        body = chunks[union[0]]["body"]
        if len(loc.encode_kept(body)[0]) > 64:
            picked.append((p["query"], body))
    with open(os.path.join(OUT, "ref_scores.tsv"), "w") as f:
        f.write("# query\tbody (single line, tabs/spaces collapsed)\tmaxsim_best_window\n")
        for q, body in picked:
            one = " ".join(body.split())
            # Score the COLLAPSED text, because that is the string the TSV
            # carries and therefore the only string the Rust side can tokenize.
            # Scoring the original here while writing the collapsed form would
            # compare two different tokenizations and fail for the wrong reason.
            qm, _ = loc._matrix(q)
            dm, _ = loc._matrix(one)
            # score every 32-token window at stride 16, take the best
            span = 32
            stride = 16
            spans = []
            i = 0
            while i < len(dm):
                spans.append((i, min(i + span, len(dm))))
                if i + span >= len(dm):
                    break
                i += stride
            if not spans:
                score = 0.0
            else:
                sc = loc.score_spans(qm, dm, spans, rule="mean")
                score = float(np.max(sc))
            f.write(f"{q}\t{one}\t{repr(score)}\n")
    print(f"ref_scores.tsv: {len(picked)} (query, chunk) pairs", file=sys.stderr)


if __name__ == "__main__":
    main()
