#!/usr/bin/env python3
"""The D arms: per-token MaxSim locator picks a window, hs1 judges it.

REUSES (never re-runs) the committed arms from `bench/window-locator-hs1/arms.json`:
  rank_A      top-110 slice (the shipped unit)
  rank_B110   potion MEAN-pool pick (the arm that failed)
  rank_C110   ORACLE, hs1 scores every window (the ceiling)
Those are read at scoring time by `score_d_arms.py`; this file writes only the
D-arm ranks, which is why the two files can be diffed against each other.

ARMS
  D110-maxsim   4x110w windows @ 0/55/110/165, score = mean_i max_j  (MaxSim)
  D220-maxsim   3x220w windows @ 0/110/220,   score = mean_i max_j
  D110-top5     4x110w windows,               score = sum of best 5 query rows
  D128tok       fixed 128-token spans, stride 64, snapped to words  (diagnostic)
  D256tok       fixed 256-token spans, stride 128, snapped to words (diagnostic)

WHY 110w IS THE PRIMARY ARM: it shares its candidate TEXT with B110 and A, so
the only thing that changes is which window is chosen. Comparing D110 against
B110 is therefore a pure picker comparison, which is the question. The token
arms change the window SET as well and are reported as diagnostics.

ONE MODEL SESSION: potion tables are numpy (no ORT), hs1 is the only session.
f2llm is never loaded — the reference arms come from disk.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

OFF_110 = (0, 55, 110, 165)
OFF_220 = (0, 110, 220)
POTION = f"{EGR}/models/potion"
HS1 = f"{EGR}/models/hs-rerank-1"

# (arm name, kind, width, offsets, stride, rule)
ARM_SPECS = {
    "D110-maxsim": ("word", 110, OFF_110, None, "mean"),
    "D220-maxsim": ("word", 220, OFF_220, None, "mean"),
    "D110-top5": ("word", 110, OFF_110, None, "top5"),
    "D128tok": ("token", 128, None, 64, "mean"),
    "D256tok": ("token", 256, None, 128, "mean"),
    # POST-HOC, added AFTER the pre-registered arms were scored. A diagnostic on
    # idx 40 showed a 32-token window landing exactly on the answer line and
    # moving hs1's logit from -9.4 to -6.2, so the width was swept to see
    # whether that is a general effect or one query. These arms are NOT part of
    # the pre-registered gate and the report labels them as such.
    "D32tok": ("token", 32, None, 16, "mean"),
    "D48tok": ("token", 48, None, 24, "mean"),
}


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
    ap.add_argument("--limit", type=int, default=0, help="1 = dry run")
    ap.add_argument("--arms", default=",".join(ARM_SPECS))
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator, word_spans
    from potion_static import PotionStatic

    t0 = time.time()
    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    locator_load = time.time() - t0
    # The trap this probe exists to avoid: a baked-in 512-token cap would make
    # every long chunk read only its head, and the locator would look broken
    # for a reason that is not the arithmetic.
    all_tokens = [len(loc.encode_kept(b)[0]) for b in bodies]
    print(
        f"load: potion table + tokenizer {locator_load:.2f}s | "
        f"chunk tokens: max={max(all_tokens)} median={int(np.median(all_tokens))} "
        f"n==512={sum(1 for x in all_tokens if x == 512)}",
        file=sys.stderr,
    )
    if any(x == 512 for x in all_tokens) and max(all_tokens) > 512:
        print("FAIL: a chunk reads exactly 512 tokens — truncation is baked in", file=sys.stderr)
        return 1

    t0 = time.time()
    judge = Hs1(HS1, intra=a.intra)
    print(f"load: hs1 session {time.time()-t0:.2f}s | artifact {judge.identity()}", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    records = []
    t_arm = {k: 0.0 for k in arms}
    t_pick = 0.0

    for qi, p in enumerate(qs):
        union = p["union"]
        if not union:
            continue
        cand_names = [names[i] for i in union]
        cand_bodies = [bodies[i] for i in union]
        targets = p["targets"]
        rel_set = set(p["rel_in_union"])
        rec = {
            "idx": qi,
            "stratum": p["stratum"],
            "query": p["query"],
            "targets": targets,
            "n_union": len(union),
            "rel_in_union": p["rel_in_union"],
            "rel_word_counts": [len(bodies[i].split()) for i in p["rel_in_union"]],
        }

        # ---- pick once per arm, then judge the picked texts ---------------
        for arm in arms:
            kind, width, offsets, stride, rule = ARM_SPECS[arm]
            t = time.time()
            picked, docs = [], []
            for s, b in enumerate(cand_bodies):
                r = loc.pick(
                    p["query"], b, kind, width,
                    offsets or (0,), stride, rule, label=f"{arm}/{qi}/{s}",
                )
                picked.append({
                    "window": r["window_index"],
                    "word_offset": r["word_offset"],
                    "word_end": r["word_end"],
                    "n_windows": r["n_windows"],
                    "loc_score": r["score"],
                    "words": len(r["text"].split()),
                })
                docs.append(r["text"])
            t_pick += time.time() - t

            t = time.time()
            sc = judge.score_pairs([(p["query"], d) for d in docs], f"{arm}/{qi}")
            t_arm[arm] += time.time() - t
            order = order_of(sc)
            rec[f"rank_{arm}"] = rank_of(order, cand_names, targets)
            rec[f"rel_logit_{arm}"] = max(
                (float(sc[s]) for s, i in enumerate(union) if i in rel_set), default=None
            )
            rec[f"picked_{arm}"] = [pk for s, pk in enumerate(picked) if union[s] in rel_set]

        # How many candidates had a real choice at all (window count > 1)?
        rec["n_multi_window_110"] = sum(
            1 for b in cand_bodies if len(word_spans(b)) > 110
        )
        records.append(rec)
        with open(a.out, "w") as f:
            json.dump({
                "pools": a.pools,
                "artifact": judge.identity(),
                "arms": arms,
                "arm_specs": {k: {"kind": v[0], "width": v[1],
                                  "offsets": list(v[2]) if v[2] else None,
                                  "stride": v[3], "rule": v[4]}
                              for k, v in ARM_SPECS.items() if k in arms},
                "windows_110": list(OFF_110),
                "windows_220": list(OFF_220),
                "records": records,
                "timings_s": dict(t_arm, pick=t_pick),
                "max_pair_tokens": judge.max_pair_tokens,
                "max_chunk_tokens": max(all_tokens),
                "n_pairs": judge.n_pairs,
            }, f, indent=1)
        print(
            f"[{qi:2d}] " + " ".join(f"{arm}={rec.get(f'rank_{arm}')}" for arm in arms)
            + f" mult={rec['n_multi_window_110']} relwc={rec['rel_word_counts']} "
            f"{p['query'][:40]!r}",
            file=sys.stderr,
        )

    print(
        f"done {len(records)} queries | "
        + " ".join(f"{k}={v:.2f}s" for k, v in t_arm.items())
        + f" pick={t_pick:.2f}s | pairs={judge.n_pairs} "
        f"max_pair_tokens={judge.max_pair_tokens} max_chunk_tokens={max(all_tokens)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
