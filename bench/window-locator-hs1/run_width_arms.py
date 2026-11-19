#!/usr/bin/env python3
"""Width arms: plain wider slices (Part 1), conditional windows (Part 2),
and the best-of-both ceiling (Part 3).

S110 is NOT re-run — it is arm A, read from `arms.json` by the scorer.

Each record carries, per arm, the hs1 scores in CALLER order plus how many
pairs that arm cost, so the scorer can report both quality and the price.
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

POTION = f"{EGR}/models/potion"
HS1 = f"{EGR}/models/hs-rerank-1"

# PART 1: plain top-slice widths. No picker, no windows, one text per chunk.
SLICE_WIDTHS = (150, 200, 250, 300, 400)
# (arm label, kind, parameter)
ARMS = (
    [("S" + str(w), "slice", w) for w in SLICE_WIDTHS]
    + [("B32", "cond", 32), ("B64", "cond", 64)]
    + [("X200-32", "ceiling", (200, 32))]
)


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
    ap.add_argument("--arms", default="")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()
    wanted = [x for x in a.arms.split(",") if x] or [x[0] for x in ARMS]
    arms = [x for x in ARMS if x[0] in wanted]

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator
    from potion_static import PotionStatic
    from slice_width import WORD_FLOOR, plan_conditional, slice_words

    t0 = time.time()
    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    print(f"load: potion table + tokenizer {time.time()-t0:.2f}s", file=sys.stderr)

    toks = [len(loc.encode_kept(b)[0]) for b in bodies]
    n512 = sum(1 for x in toks if x == 512)
    print(f"chunk tokens: max={max(toks)} median={int(np.median(toks))} n==512={n512}",
          file=sys.stderr)
    if n512 and max(toks) > 512:
        print("FAIL: a chunk reads exactly 512 tokens — truncation is baked in",
              file=sys.stderr)
        return 1

    t0 = time.time()
    judge = Hs1(HS1, intra=a.intra)
    print(f"load: hs1 {time.time()-t0:.2f}s | {judge.identity()}", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    records, t_arm = [], {k: 0.0 for k, _, _ in arms}
    for qi, p in enumerate(qs):
        union = p["union"]
        if not union:
            continue
        cand_names = [names[i] for i in union]
        cand_bodies = [bodies[i] for i in union]
        targets = p["targets"]
        rel = set(p["rel_in_union"])
        rec = {"idx": qi, "stratum": p["stratum"], "query": p["query"],
               "targets": targets, "n_union": len(union),
               "rel_in_union": p["rel_in_union"],
               "rel_word_counts": [len(bodies[i].split()) for i in p["rel_in_union"]],
               "rel_tokens": [len(loc.encode_kept(bodies[i])[0]) for i in p["rel_in_union"]]}

        for lbl, kind, param in arms:
            t = time.time()
            # Text per chunk + the number of hs1 pairs that text costs.
            # `param` is an int for slice/cond and a (wide, span) tuple for the
            # ceiling arm; the branch on `kind` is what decides, and each branch
            # unpacks its own param rather than sharing a union.
            per_chunk_texts: List[List[str]] = []
            plan: List[dict] = []
            for b in cand_bodies:
                if kind == "slice":
                    w = int(param) if not isinstance(param, tuple) else param[0]
                    per_chunk_texts.append([slice_words(b, w)])
                    plan.append({"windowed": False, "reason": f"S{w}", "n": 1})
                elif kind == "cond":
                    span = int(param) if not isinstance(param, tuple) else param[0]
                    texts, pr = plan_conditional(b, span, loc)
                    per_chunk_texts.append(texts)
                    plan.append(pr)
                else:  # ceiling: wide slice AND the windows, max of both
                    wide_w, span = param
                    texts, pr = plan_conditional(b, int(span), loc)
                    cand = [slice_words(b, int(wide_w))]
                    if len(texts) > 1:
                        cand += texts
                    per_chunk_texts.append(cand)
                    plan.append(pr)
            pairs_used = sum(len(x) for x in per_chunk_texts)
            t_arm[lbl] += time.time() - t

            # ---- one batched call per arm, still ONE hs1 session -------------
            t = time.time()
            flat_q, flat_d, owner = [], [], []
            for s, texts in enumerate(per_chunk_texts):
                for d in texts:
                    flat_q.append(p["query"])
                    flat_d.append(d)
                    owner.append(s)
            got = judge.score_pairs(list(zip(flat_q, flat_d)), f"{lbl}/{qi}")
            best: Dict[int, float] = {}
            for s, v in zip(owner, got):
                if s not in best or v > best[s]:
                    best[s] = float(v)
            sc = np.array([best[s] for s in range(len(cand_bodies))])
            t_arm[lbl] += time.time() - t

            order = order_of(sc)
            rec[f"rank_{lbl}"] = rank_of(order, cand_names, targets)
            rec[f"rel_logit_{lbl}"] = max(
                (float(sc[s]) for s, i in enumerate(union) if i in rel), default=None)
            rec[f"pairs_{lbl}"] = pairs_used
            rec[f"plan_{lbl}"] = [pk for s, pk in enumerate(plan) if union[s] in rel]

        records.append(rec)
        with open(a.out, "w") as f:
            json.dump({
                "pools": a.pools, "artifact": judge.identity(),
                "arms": [x[0] for x in arms], "word_floor": WORD_FLOOR,
                "slice_widths": list(SLICE_WIDTHS),
                "records": records, "timings_s": t_arm,
                "max_pair_tokens": judge.max_pair_tokens,
                "max_chunk_tokens": max(toks), "n_tokens_512": n512,
                "n_pairs": judge.n_pairs,
            }, f, indent=1)
        print(f"[{qi:2d}] " + " ".join(f"{l}={rec.get(f'rank_{l}')}" for l, _, _ in arms)
              + f" relwc={rec['rel_word_counts']} {p['query'][:38]!r}", file=sys.stderr)

    print(f"done {len(records)} q | "
          + " ".join(f"{k}={v:.1f}s" for k, v in t_arm.items())
          + f" | pairs={judge.n_pairs} max_pair={judge.max_pair_tokens}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
