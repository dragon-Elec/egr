#!/usr/bin/env python
"""Per-shape latency + peak RSS for ONE runtime in ONE process.

Runs one shape per process on purpose: ru_maxrss is a process-wide high-water
mark, so five shapes in one process would report shape 5's peak for all of
them. A shape's RSS is only attributable if it is the only shape the process
ever ran.

The tokenization/padding path is bigate_lib's (copy of the committed gate
harness): synthetic ids, attention_mask=1, then the runtime call. Random ids
are what the committed 774/663/4930/1158/8107 ms ORT baselines were measured
with (bench/bekko-embedding-v1/smoke.py), so the comparison is like-for-like.

Usage: latency.py --runtime ov|ort --shape 32x700 --reps 3
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True, choices=["ov", "ort"])
    ap.add_argument("--shape", required=True, help="BxL, e.g. 28x160")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None,
                    help="OV inference_num_threads (ORT is fixed at intra=6)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sys.path.insert(0, HERE)
    from emb_lib import get, peak_mb, rss_mb

    B, L = (int(x) for x in a.shape.split("x"))
    t0 = time.time()
    m = get(a.runtime, **({"threads": a.threads} if a.threads else {}))
    load_s = time.time() - t0
    rss_after_load = rss_mb()

    rng = np.random.default_rng(0)
    ids = rng.integers(3, 250000, size=(B, L), dtype=np.int64)
    mask = np.ones((B, L), dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": mask}

    def run():
        if a.runtime == "ov":
            return m.comp([ids, mask])[m._out]
        return m.sess.run([m.out], feed)[0]

    run()  # warm: first call allocates the activation arena
    rss_after_warm = rss_mb()
    times = []
    for _ in range(a.reps):
        t = time.time()
        run()
        times.append(time.time() - t)

    rec = {"runtime": a.runtime, "shape": a.shape, "B": B, "L": L, "reps": a.reps,
           "times_ms": [round(x * 1000, 1) for x in times],
           "median_ms": round(statistics.median(times) * 1000, 1),
           "min_ms": round(min(times) * 1000, 1),
           "tokens": B * L,
           "us_per_tok": round(statistics.median(times) * 1e6 / (B * L), 1),
           "load_s": round(load_s, 2),
           "rss_after_load_mb": round(rss_after_load),
           "rss_after_warm_mb": round(rss_after_warm),
           "peak_rss_mb": round(peak_mb()),
           "threads": getattr(m, "threads", 6)}
    print(json.dumps(rec), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
