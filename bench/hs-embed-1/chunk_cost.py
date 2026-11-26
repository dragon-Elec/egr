#!/usr/bin/env python3
"""Cost of ONE egr chunk, same text for both models: ms, tokens, ms/token.

bench_speed.py compares equal TOKEN counts, which flatters a model whose
tokenizer cuts code into more pieces. egr pays per CHUNK, and a chunk is a
2,000-char slice of text (pyegr.chunker.chunk_max_chars), so the question is
what one chunk costs each model.

Fixed input: corpus docs truncated to exactly 1,800 chars, first 128 of them.
Both models see identical strings; each tokenises them its own way.

Usage: python3 chunk_cost.py --model hs|f2llm --out results/chunkcost-<m>.json
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bekko-embedding-v1/gate-results"))
from hsembed_lib import HsEmbed, rss_mb  # noqa: E402

N = 128
CHARS = 1800


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hs", choices=["hs", "f2llm"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    docs = [c["code"] for c in json.load(open(os.path.join(HERE, "coreb_v2603.json")))["corpus"]]
    texts = [d[:CHARS] for d in docs if len(d) >= CHARS][:N]
    assert len(texts) == N, f"only {len(texts)} docs long enough"

    if a.model == "hs":
        m = HsEmbed(max_tok=2048)
    else:
        from bigate_lib import F2llm  # noqa: E402

        m = F2llm()

    lens = [len(m.tok.encode(t).ids) for t in texts]
    times = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        m.embed(texts)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    ntok = sum(lens)
    res = {
        "model": a.model,
        "chars_per_chunk": CHARS,
        "n": N,
        "tokens_mean": round(ntok / N, 1),
        "tokens_max": max(lens),
        "ms_per_chunk": round(1000 * med / N, 2),
        "chunks_per_s": round(N / med, 2),
        "tokens_per_s": round(ntok / med, 1),
        "ms_per_1k_chars": round(1000 * med / (N * CHARS / 1000), 2),
        "peak_rss_mb": round(rss_mb(), 1),
        "runs_s": [round(t, 2) for t in times],
    }
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(os.path.join(HERE, a.out), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
