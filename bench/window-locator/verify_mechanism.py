#!/usr/bin/env python3
"""Mechanism check: does windowing move the RELEVANT chunk's judge score?

For every (query, expected-chunk) pair whose chunk exceeds the 110-word slice,
score the chunk three ways with f2llm:
  slice   = slice_words(body, 110)                       (Arm A's input)
  locator = the window potion picks                      (Arm B's input)
  oracle  = the window f2llm likes best of all 4         (Arm C's input)
and record where in the chunk the lexically matching line actually sits, in
words. That last number is the whole question: if the answer text is inside
word 0..110, no windowing scheme can expose anything new.

Cheap: ~9 queries x <=3 chunks x <=4 windows. Writes results/mechanism.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

from judge_f2llm import F2llm  # noqa: E402
from potion_static import PotionStatic  # noqa: E402

SLICE_WORDS = 110
OFFSETS = (0, 90, 180, 270)
POTION = f"{EGR}/models/potion"
F2LLM = f"{EGR}/models/f2llm80"


def slice_words(body, n=SLICE_WORDS):
    return " ".join(body.split()[:n])


def word_offset_of(body, needle):
    """Start/end word offset of the first line containing `needle` (lowercase)."""
    pos = 0
    for line in body.split("\n"):
        n = len(line.split())
        if needle.lower() in line.lower():
            return pos, pos + n, line.strip()[:110]
        pos += n
    return None


def main():
    pools = json.load(open(f"{HERE}/results/pools_committed.json"))
    chunks = pools["chunks"]
    recs = json.load(open(f"{HERE}/results/arms_committed.json"))["records"]
    # lexical needles used to find the answer line — the same hand-picked
    # anchors the report cites, named here so the claim is checkable.
    needles = {
        40: "disconnect", 41: "oom", 42: "i/o error", 43: "failed password",
        45: "critical temperature", 46: "out of memory: killed process",
        47: "failed password", 48: "device descriptor read/64", 49: "call trace",
    }
    ps = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    judge = F2llm(F2LLM)

    out = []
    for r in recs:
        if not r.get("rel_has_long_chunk"):
            continue
        q = r["query"]
        qp = ps.embed_ids(ps.encode(q))
        qv = judge.query_vec(q)
        for ci in r["rel_in_union"]:
            body = chunks[ci]["body"]
            wins = ps.windows(body, SLICE_WORDS, OFFSETS)
            if len(wins) == 1:
                continue
            texts = [slice_words(w) for w in wins]
            # potion's pick
            psims = [float(ps.embed_ids(ps.encode(t)) @ qp) for t in texts]
            pick = int(np.argmax(psims))
            # f2llm's per-window cosine (the oracle pick)
            name = os.path.basename(chunks[ci]["path"])
            fsims = judge.score_docs(qv, texts, [name] * len(texts))
            oracle = int(np.argmax(fsims))
            # Arm A's input is window 0 by definition
            rec = {
                "idx": r["idx"],
                "query": q,
                "chunk_idx": ci,
                "target": name,
                "chunk_words": len(body.split()),
                "n_windows": len(wins),
                "potion_pick": pick,
                "potion_scores": [round(x, 4) for x in psims],
                "f2llm_scores": [round(float(x), 4) for x in fsims],
                "f2llm_oracle_pick": oracle,
                "arm_a_rank": r["best_rank_a"],
                "arm_b_rank": r["best_rank_b"],
                "arm_c_rank": r["best_rank_c"],
                "answer_at_words": word_offset_of(body, needles.get(r["idx"], "")),
            }
            out.append(rec)

    # how many relevant-chunk picks had f2llm LOWER than window 0
    lower = sum(1 for x in out if x["f2llm_scores"][x["potion_pick"]] < x["f2llm_scores"][0])
    higher = sum(1 for x in out if x["f2llm_scores"][x["potion_pick"]] > x["f2llm_scores"][0])
    agree = sum(1 for x in out if x["potion_pick"] == x["f2llm_oracle_pick"])

    # THE decisive subset: relevant chunks whose matching answer line starts at
    # or past word 110. Below that boundary the judge already reads the answer,
    # so no windowing scheme can expose anything.
    answer_past = [x for x in out if x["answer_at_words"] and x["answer_at_words"][0] >= SLICE_WORDS]
    covered = [x for x in out if x["answer_at_words"] and x["answer_at_words"][0] < SLICE_WORDS]
    no_anchor = [x for x in out if not x["answer_at_words"]]
    # Of the past-boundary chunks, did f2llm actually prefer the window that
    # contains the answer over window 0? That is the only path by which
    # windowing can help a rank.
    helped = [
        x for x in answer_past if x["f2llm_scores"][x["potion_pick"]] > x["f2llm_scores"][0]
    ]
    oracle_past = [
        x for x in answer_past if x["f2llm_scores"][x["f2llm_oracle_pick"]] > x["f2llm_scores"][0]
    ]

    summary = {
        "n_relevant_long_chunks": len(out),
        "locator_pick_scored_lower_than_window0": lower,
        "locator_pick_scored_higher_than_window0": higher,
        "locator_agrees_with_f2llm_oracle": agree,
        "answer_line_past_slice": len(answer_past),
        "answer_line_inside_slice": len(covered),
        "no_lexical_anchor_found": len(no_anchor),
        "answer_past_slice_and_locator_helped": len(helped),
        "answer_past_slice_and_oracle_helped": len(oracle_past),
        "detail": out,
    }
    with open(f"{HERE}/results/mechanism.json", "w") as f:
        json.dump(summary, f, indent=1)

    print(f"relevant long chunks: {len(out)}")
    print(f"  locator pick scored LOWER than window 0 in f2llm: {lower}")
    print(f"  locator pick scored HIGHER: {higher}")
    print(f"  locator agrees with f2llm's oracle pick: {agree}")
    print(f"  ANSWER LINE past word 110: {len(answer_past)}  "
          f"inside: {len(covered)}  no anchor found: {len(no_anchor)}")
    print(f"  of the past-slice ones, locator helped: {len(helped)}; "
          f"f2llm oracle helped: {len(oracle_past)}")
    print()
    for x in out:
        a = x["answer_at_words"]
        print(f"idx{x['idx']:<3} {x['target']:<12} {x['chunk_words']:>4}w  "
              f"potion_pick={x['potion_pick']} oracle_pick={x['f2llm_oracle_pick']}  "
              f"f2llm={x['f2llm_scores']}  "
              f"answer_words={a[:2] if a else None}")


if __name__ == "__main__":
    main()
