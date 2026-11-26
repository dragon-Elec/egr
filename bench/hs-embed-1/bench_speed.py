#!/usr/bin/env python3
"""Throughput of hs-embed-1 on THIS box at egr's shapes. One model per process.

Measures, for hs-embed-1 and (in a separate run) the f2llm comparator:
  - load time (tokenizer + ONNX session) and peak RSS after load
  - tokens/s, chunks/s and ms/chunk INCLUDING tokenisation at the chunk shape the
    brief names (140-200 tokens), which is egr's 2,000-char chunk cap of code
  - the same at CoREB doc shape (mean 775 tokens), the shape the retrieval
    benchmark actually pays
  - query shape (~30 tokens)

The batching rule is egr's (rows x max_len^2 <= 1e6, batches sorted by length), so
these numbers include the cost of that rule. A single 8,192-token forward is NOT
measured: one global layer's scores would be 6 x 8192^2 x 4 B = 1.6 GB and this
box has ~3 GB free. 2,048 is measured instead.

Usage: python3 bench_speed.py [--model hs|f2llm] [--n 256] [--reps 2]
"""
import argparse
import json
import os
import statistics
import sys
import time


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE),
                                "bekko-embedding-v1/gate-results"))
from hsembed_lib import HsEmbed, rss_mb, sub_batches  # noqa: E402


def corpus_texts() -> list[str]:
    return [c["code"] for c in json.load(open(os.path.join(HERE, "coreb_v2603.json")))["corpus"]]


def take(texts: list[str], tok, lo: int, hi: int, n: int) -> list[tuple[str, list[int]]]:
    out = []
    for t in texts:
        ids = tok.encode(t).ids
        if lo <= len(ids) <= hi:
            out.append((t, ids))
            if len(out) >= n:
                break
    return out


def time_embed(m, pairs: list[tuple[str, list[int]]], reps: int) -> dict:
    """Wall time of embed(texts) INCLUDING tokenisation, both models measured the same way."""
    texts = [t for t, _ in pairs]
    id_lists = [i for _, i in pairs]
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        m.embed(texts)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    ntok = sum(len(x) for x in id_lists)
    return {
        "n": len(id_lists),
        "mean_tok": round(ntok / len(id_lists), 1),
        "batches": len(sub_batches([len(x) for x in id_lists])),
        "wall_s": round(med, 3),
        "tokens_per_s": round(ntok / med, 1),
        "ms_per_chunk": round(1000 * med / len(id_lists), 2),
        "chunks_per_s": round(len(id_lists) / med, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hs", choices=["hs", "f2llm"])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    texts = corpus_texts()
    print(f"corpus texts {len(texts)}, peak RSS before load {rss_mb():.0f} MB", flush=True)

    t0 = time.perf_counter()
    if a.model == "hs":
        m = HsEmbed(max_tok=2048)
    else:
        from bigate_lib import F2llm  # noqa: E402

        m = F2llm()
    res: dict = {"model": a.model,
                 "load_ms": round((time.perf_counter() - t0) * 1000),
                 "rss_after_load_mb": round(rss_mb(), 1)}
    print(f"{a.model} load {res['load_ms']} ms  peak RSS {res['rss_after_load_mb']} MB", flush=True)

    chunk_ids = take(texts, m.tok, 140, 200, a.n)
    res["chunk_140_200"] = time_embed(m, chunk_ids, a.reps)
    print("chunk 140-200:", json.dumps(res["chunk_140_200"]), flush=True)

    def toks(ts):
        return m.encode(ts) if hasattr(m, "encode") else [m.tok.encode(t).ids for t in ts]

    t0 = time.perf_counter()
    for _ in range(3):
        toks(texts[: a.n])
    res["tokenise_ms_per_chunk"] = round(1000 * (time.perf_counter() - t0) / 3 / a.n, 3)
    print(f"tokenise {res['tokenise_ms_per_chunk']} ms/chunk", flush=True)

    q_ids = take(texts, m.tok, 20, 40, a.n)
    res["query_20_40"] = time_embed(m, q_ids, a.reps)
    print("query 20-40:", json.dumps(res["query_20_40"]), flush=True)

    # CoREB doc shape: 700-850 tokens, the band around the corpus mean of 775.
    d_ids = take(texts, m.tok, 700, 850, 32)
    res["doc_700_850"] = time_embed(m, d_ids, max(1, a.reps - 1))
    print("doc 700-850:", json.dumps(res["doc_700_850"]), flush=True)

    # At the 2,048 cap: one row per forward by the attention budget.
    l_ids = take(texts, m.tok, 2000, 2048, 8)
    if l_ids:
        res["doc_2000_2048"] = time_embed(m, l_ids, 1)
        print("doc 2000-2048:", json.dumps(res["doc_2000_2048"]), flush=True)

    res["peak_rss_mb"] = round(rss_mb(), 1)
    print(f"peak RSS {res['peak_rss_mb']} MB", flush=True)
    if a.out:
        json.dump(res, open(os.path.join(HERE, a.out), "w"), indent=1)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
