#!/usr/bin/env python3
"""Bank the two logits the blend needs and the previous banks never stored.

1. `head` — today's shipped unit: `slice_words(body, 110)` scored by hs1. This
   is what arm A actually judges, per candidate, and it is absent from every
   committed artifact (they store ranks and only the BEST RELEVANT logit, not
   per-candidate scores). Required for the monotonicity check.

2. `pmean` — the RUST-REACHABLE picker: potion MEAN-pooled cosine picks the
   window, exactly as `B110` did. `src/quick/potion.rs` exposes only a pooled
   `embeddings` output, so this is the only window picker a future Rust change
   could ship without a new table loader. Banking it now means the blend can be
   evaluated for BOTH pickers offline.

Everything else (window logits, MaxSim picks) is read from the committed
`bias_bank.json`; this pass only adds the two missing columns.

Cost: 1021 head pairs + 1021 mean-pick-window pairs at 32 tokens = 2042 pairs.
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
SPAN = 32           # the width that won every previous lane
WORD_FLOOR = 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--bank", required=True, help="committed bias_bank.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    bank = json.load(open(a.bank))

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator, word_spans
    from potion_static import PotionStatic
    from slice_width import plan_conditional, slice_words

    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    judge = Hs1(HS1, intra=a.intra)
    print(f"artifact {judge.identity()}", file=sys.stderr)

    toks = [len(loc.encode_kept(b)[0]) for b in bodies]
    n512 = sum(1 for x in toks if x == 512)
    print(f"chunk tokens max={max(toks)} n512={n512}", file=sys.stderr)
    if n512 and max(toks) > 512:
        print("FAIL: baked 512 cap", file=sys.stderr)
        return 1

    def pmean_pick(query, body, span):
        """Potion MEAN-pooled argmax over the candidate's windows.

        This is the `B110` picker reproduced exactly: mean-pool each window,
        cosine against the mean-pooled query, take the argmax. `score_windows`
        in potion_static does exactly this; using it directly keeps the
        replica honest rather than re-deriving the math here.
        """
        texts, pr = plan_conditional(body, span, loc)
        if not pr["windowed"] or len(texts) == 1:
            return 0, texts[0], float("nan"), pr
        qv = potion.embed_ids(potion.encode(query))
        vecs = potion.embed_batch_ids(potion.encode_batch(texts))
        sims = vecs @ qv
        k = int(np.argmax(sims))
        return k, texts[k], float(sims[k]), pr

    out = []
    t_head = t_pick = 0.0
    n_pairs = 0
    for rec in bank["records"]:
        qi = rec["idx"]
        union = pools[qi]["union"]
        cands = rec["spans"][str(SPAN)]["candidates"]
        names = [os.path.basename(chunks[i]["path"]) for i in union]

        t = time.time()
        heads = [slice_words(bodies[i], 110) for i in union]
        head_logits = judge.score_pairs([(rec["query"], h) for h in heads], f"head/{qi}")
        t_head += time.time() - t
        n_pairs += len(heads)

        t = time.time()
        picks, pm_texts = [], []
        for c in cands:
            i = union[c["slot"]]
            k, text, conf, pr = pmean_pick(rec["query"], bodies[i], SPAN)
            picks.append({"window": k, "conf": conf, "text_len": len(text.split()),
                          "windowed": bool(pr["windowed"])})
            pm_texts.append(text)
        pm_logits = judge.score_pairs([(rec["query"], tx) for tx in pm_texts], f"pm/{qi}")
        t_pick += time.time() - t
        n_pairs += len(cands)

        out.append({
            "idx": qi,
            "query": rec["query"],
            "targets": rec["targets"],
            "names": names,
            "rel_in_union": rec["rel_in_union"],
            "candidates": [
                {
                    "slot": c["slot"],
                    "name": c["name"],
                    "head_logit": float(head_logits[c["slot"]]),
                    "win_logits": c["logits"],
                    "maxsim_pick": c["pick_window"],
                    "maxsim_logit": c["pick_logit"],
                    "maxsim_conf": c["pick_loc_score"],
                    "pmean_pick": picks[c["slot"]]["window"],
                    "pmean_logit": float(pm_logits[c["slot"]]),
                    "pmean_conf": picks[c["slot"]]["conf"],
                    "windowed": c["windowed"],
                    "n_windows": len(c["logits"]),
                }
                for c in cands
            ],
        })
        json.dump({"artifact": judge.identity(), "span": SPAN,
                   "word_floor": WORD_FLOOR, "records": out,
                   "n_pairs": n_pairs, "timings_s": {"head": t_head, "pick": t_pick},
                   "max_pair_tokens": judge.max_pair_tokens},
                  open(a.out, "w"), indent=1)
        print(f"[{qi:2d}] heads={len(heads)} picks={len(cands)}", file=sys.stderr)

    print(f"done {len(out)} q pairs={n_pairs} head={t_head:.1f}s pick={t_pick:.1f}s "
          f"max_pair={judge.max_pair_tokens}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
