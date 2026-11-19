#!/usr/bin/env python3
"""Window bank: ONE inference pass that makes every bias-corrected arm scorable offline.

Scores EVERY window of every candidate at 32 and 64 tokens and stores the
per-window hs1 logits, plus the MaxSim locator's choice for each candidate.
After that run, no further inference is needed for:

  * corrected-window arms (`bias_correct.correct` over the stored logits)
  * the picker arm (the logit at the locator-chosen window — ONE pair per
    candidate, so `corr(score, N)` is zero BY CONSTRUCTION)
  * the floor variants of both

This is why the lane is fast: one pass, then statistics.

Cost accounting, stated up front so the arms table can price each design:
  * corrected-window (all windows) : ~10036 pairs at 32tok, ~5281 at 64tok
  * picker (one window per chunk)  : exactly `n_union` pairs = the SHIPPED cost

No new model, no new artifact. Reuses `judge_hs1.Hs1`, `locator_maxsim`,
`slice_width.plan_conditional`, `pools.json`.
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

POTION = f"{EGR}/models/potion"
HS1 = f"{EGR}/models/hs-rerank-1"
SPANS = (32, 64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="1 = dry run")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator
    from potion_static import PotionStatic
    from slice_width import WORD_FLOOR, plan_conditional

    t0 = time.time()
    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    print(f"load: potion {time.time()-t0:.2f}s", file=sys.stderr)

    toks = [len(loc.encode_kept(b)[0]) for b in bodies]
    n512 = sum(1 for x in toks if x == 512)
    print(f"chunk tokens max={max(toks)} median={int(np.median(toks))} n512={n512}",
          file=sys.stderr)
    if n512 and max(toks) > 512:
        print("FAIL: 512-token cap baked in", file=sys.stderr)
        return 1

    t0 = time.time()
    judge = Hs1(HS1, intra=a.intra)
    print(f"load: hs1 {time.time()-t0:.2f}s | {judge.identity()}", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    records = []
    t_span = {s: 0.0 for s in SPANS}
    total_pairs = 0

    for qi, p in enumerate(qs):
        union = p["union"]
        if not union:
            continue
        cand_names = [names[i] for i in union]
        cand_bodies = [bodies[i] for i in union]
        rec = {"idx": qi, "stratum": p["stratum"], "query": p["query"],
               "targets": p["targets"], "names": cand_names,
               "rel_in_union": p["rel_in_union"],
               "rel_word_counts": [len(bodies[i].split()) for i in p["rel_in_union"]],
               "n_union": len(union), "word_floor": WORD_FLOOR, "spans": {}}

        for span in SPANS:
            t = time.time()
            # Every window text, and the locator's choice per candidate.
            flat, owner, pick = [], [], []
            for s, b in enumerate(cand_bodies):
                texts, pr = plan_conditional(b, span, loc)
                if pr["windowed"]:
                    best = loc.pick(p["query"], b, "token", span, stride=span // 2,
                                    label=f"{span}/{qi}/{s}")
                    chosen = int(best["window_index"])
                    woff = int(best["word_offset"])
                    lscore = float(best["score"])
                else:
                    # Floor-protected or fits-in-one-window: `plan_conditional`
                    # produced exactly ONE text, so there is exactly one thing
                    # to pick and no locator question to ask. Calling `pick`
                    # here would return an index into a token-window list that
                    # this candidate never enters (found: 312 candidates with a
                    # pick index past their single text).
                    chosen, woff, lscore = 0, 0, float("nan")
                pick.append({"chosen": chosen,
                             "word_offset": woff,
                             "loc_score": lscore,
                             "n_windows_text": len(texts),
                             "windowed": bool(pr["windowed"]),
                             "reason": pr["reason"]})
                for k, tx in enumerate(texts):
                    flat.append(tx)
                    owner.append((s, k))
            logits = judge.score_pairs([(p["query"], tx) for tx in flat], f"bank{span}/{qi}")
            total_pairs += len(flat)
            per = {}
            for (s, k), v in zip(owner, logits):
                per.setdefault(str(s), {})[str(k)] = float(v)
            t_span[span] += time.time() - t

            note = []
            for s in range(len(cand_bodies)):
                d = per.get(str(s), {})
                ch = pick[s]["chosen"]
                note.append({
                    "slot": s,
                    "name": cand_names[s],
                    "logits": [d[str(k)] for k in sorted(map(int, d))],
                    "pick_window": ch,
                    "pick_logit": d.get(str(ch)),
                    "pick_loc_score": pick[s]["loc_score"],
                    "windowed": pick[s]["windowed"],
                    "reason": pick[s]["reason"],
                })
            rec["spans"][str(span)] = {
                "candidates": note,
                "max_pair_tokens": judge.max_pair_tokens,
            }

        records.append(rec)
        with open(a.out, "w") as f:
            json.dump({"pools": a.pools, "artifact": judge.identity(),
                       "spans": list(SPANS), "word_floor": WORD_FLOOR,
                       "records": records, "timings_s": {str(k): v for k, v in t_span.items()},
                       "n_pairs": total_pairs,
                       "max_pair_tokens": judge.max_pair_tokens,
                       "max_chunk_tokens": max(toks), "n_tokens_512": n512},
                      f, indent=1)
        print(f"[{qi:2d}] " + " ".join(
            f"{s}tok={sum(len(c['logits']) for c in rec['spans'][str(s)]['candidates'])}w"
            for s in SPANS) + f" {p['query'][:38]!r}", file=sys.stderr)

    print(f"done {len(records)} q | " + " ".join(f"{k}={v:.1f}s" for k, v in t_span.items())
          + f" | pairs={total_pairs} max_pair={judge.max_pair_tokens}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
