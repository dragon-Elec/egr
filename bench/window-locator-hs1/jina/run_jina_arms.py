#!/usr/bin/env python3
"""jina-tiny arms over the committed window-locator pools.

ARMS (same model, same queries, same candidates; ONE variable = width)
  J-slice    jina-tiny scores (query, first 110 words)   <- the shipped hs1 shape
  J-whole    jina-tiny scores (query, WHOLE chunk)       <- the context arm

Reference arm hs1-A (36/40/45/.8133) is REUSED from the committed
bench/window-locator-hs1/arms.json — hs1 is never loaded in this process, so
this is one model session per process (jina only).

Ranking is by RAW logit, descending, stable ties (same rule as the hs1 harness).
Score ALL candidates in the union, per query — no candidate pre-filter, because
the point is whether width changes the ORDER, not whether a locator picks well.
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SLICE = 110  # src/quick/mod.rs SLICE_WORDS


def slice_words(body, n=SLICE):
    return " ".join(body.split()[:n])


def order_of(scores):
    return list(np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable"))


def rank_of(order, cand_names, targets):
    for pos, j in enumerate(order, 1):
        if cand_names[j] in targets:
            return pos
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="1 = dry run, one query")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    from judge_jina import JinaModel

    t0 = time.time()
    model_dir = os.environ.get("JINA_MODEL_DIR", HERE)
    judge = JinaModel(f"{model_dir}/model_int8.onnx", f"{model_dir}/tokenizer.json",
                      intra=a.intra)
    t_load = time.time() - t0
    ident = judge.identity()
    print(f"load: jina session {t_load:.2f}s", file=sys.stderr)
    print(f"artifact: {ident}", file=sys.stderr)
    print(f"ceremony ids: {judge.template_example}", file=sys.stderr)
    print(f"truncation probe: {judge.truncation_probe_tokens} tokens (>512 => cap detectable)",
          file=sys.stderr)
    print(f"pools: {a.pools} ({len(pools)} queries, {len(chunks)} chunks)", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    records = []
    t_arm = {"J-slice": 0.0, "J-whole": 0.0}
    lens_arm = {"J-slice": [], "J-whole": []}

    for qi, p in enumerate(qs):
        union = p["union"]
        if not union:
            continue
        cand_names = [names[i] for i in union]
        cand_bodies = [bodies[i] for i in union]
        targets = p["targets"]
        rel_set = set(p["rel_in_union"])
        rec = {
            "idx": qi, "stratum": p["stratum"], "category": p["category"],
            "query": p["query"], "targets": targets, "n_union": len(union),
            "rel_in_union": p["rel_in_union"],
            "rel_word_counts": [len(bodies[i].split()) for i in p["rel_in_union"]],
        }

        for arm, texts in (
            ("J-slice", [slice_words(b) for b in cand_bodies]),
            ("J-whole", list(cand_bodies)),
        ):
            before = len(judge.pair_lens)
            t = time.time()
            sc = judge.score_pairs([(p["query"], d) for d in texts], f"{arm}/{qi}")
            dt = time.time() - t
            t_arm[arm] += dt
            rec[f"ms_{arm}"] = dt * 1000.0
            lens_arm[arm].extend(judge.pair_lens[before:])
            o = order_of(sc)
            rec[f"rank_{arm}"] = rank_of(o, cand_names, targets)
            rec[f"rel_logit_{arm}"] = max(
                (float(sc[s]) for s, i in enumerate(union) if i in rel_set), default=None
            )
            # Full score vector, in union order: lets the scorer compute top-1 vs
            # top-2 margins, which is the only way to say a judge is FLAT rather
            # than merely wrong.
            rec[f"scores_{arm}"] = [round(float(v), 6) for v in sc]
            rec[f"order_{arm}"] = [cand_names[j] for j in o[:5]]
            rec[f"top_logit_{arm}"] = float(max(sc))

        records.append(rec)
        with open(a.out, "w") as f:
            json.dump({
                "pools": a.pools, "artifact": ident,
                "ceremony_ids": judge.template_example,
                "truncation_probe_tokens": judge.truncation_probe_tokens,
                "records": records, "timings_s": t_arm,
                "load_s": t_load, "max_pair_tokens": judge.max_pair_tokens,
                "n_pairs": judge.n_pairs,
                "pair_lens": lens_arm,
                "intra": a.intra,
            }, f, indent=1)
        print(f"[{qi:2d}] {p['stratum'][:4]} slice={rec['rank_J-slice']} "
              f"whole={rec['rank_J-whole']} relwc={rec['rel_word_counts']} "
              f"{p['query'][:44]!r}", file=sys.stderr)

    n512 = sum(1 for L in judge.pair_lens if L == 512)
    print(f"done {len(records)} queries | " +
          " ".join(f"{k}={v:.2f}s" for k, v in t_arm.items()) +
          f" | pairs={judge.n_pairs} max_pair_tokens={judge.max_pair_tokens} "
          f"pairs_at_512={n512}", file=sys.stderr)
    if n512:
        print(f"FAIL: {n512} pairs landed exactly at 512 — truncation leaked", file=sys.stderr)
        sys.exit(1)
    if judge.max_pair_tokens >= 8192:
        print(f"FAIL: max_pair_tokens {judge.max_pair_tokens} reached the 8192 ceiling",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
