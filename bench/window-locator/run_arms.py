#!/usr/bin/env python3
"""Arm A (today) vs Arm B (windowed locator) over the probe candidate pools.

Arm A — TODAY'S SHIPPED RERANK UNIT
  judge input = slice_words(body, 110) = the first 110 whitespace words.
  Score = f2llm cosine (ceremony + last-token pooling + position_ids, exactly
  src/f2llm.rs); final order = descending cosine over the candidate union.

Arm B — PROPOSED LOCATOR
  windows = 4 overlapping 110-word windows at word offsets 0/90/180/270.
  Score each window with the potion static model (table-mean math, numpy),
  take the argmax window, judge THAT with f2llm. A chunk that is already
  <=110 words yields exactly one window == Arm A's input, so the arms are
  identical there by construction (and that is reported, not hidden).

Arm C — DIAGNOSTIC, NOT PROPOSED
  judge EVERY window with f2llm and take the best. This is the oracle ceiling
  of "windowing could matter at all": if the potion locator loses to Arm A but
  Arm C wins, the idea is salvageable with a better locator; if Arm C also does
  not move the ranking, windowing itself is not the problem.

Ranking rule (identical to bench/ettin-reranker/probe_stratum.py, so Arm A is
gated against the committed ranks_f2llm_probe.json):
  a query's best_rank = rank of the first candidate in the reranked order whose
  basename is in the expected-target list; None if no expected file is in the
  union (candidate-recall miss — windowing cannot fix it, and it is NOT scored).

One model session per process: this file only loads f2llm; the potion table is
16 MB of numpy with no ORT session (see potion_static.py for why ORT cannot
expose per-token tensors).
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

SLICE_WORDS = 110           # src/quick/mod.rs SLICE_WORDS
WINDOW_OFFSETS = (0, 90, 180, 270)
POTION = f"{EGR}/models/potion"
F2LLM = f"{EGR}/models/f2llm80"
GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"


def slice_words(body, n=SLICE_WORDS):
    """src/quick/mod.rs slice_words: first n whitespace words joined by ' '."""
    return " ".join(body.split()[:n])


def rank_of(order_paths, targets):
    for pos, path in enumerate(order_paths, 1):
        if os.path.basename(path) in targets:
            return pos
    return None


def order_from_scores(scores):
    # Stable: equal cosines keep candidate order. np.argsort(-x) alone is
    # quicksort (unstable) — measured ties are absent, but stability is the
    # honest tie-break (egr sorts by cosine then by static order).
    return list(np.argsort(-np.asarray(scores), kind="stable"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True, help="output of make_pools.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="1 for a dry run")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    from judge_f2llm import F2llm
    from potion_static import PotionStatic

    t0 = time.time()
    ps = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    t_potion = time.time() - t0
    t0 = time.time()
    judge = F2llm(F2LLM, intra=a.intra)
    t_judge = time.time() - t0
    print(f"load: potion table {t_potion:.2f}s, f2llm session {t_judge:.2f}s", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    out = []
    t_arm_a = t_arm_b = t_loc = t_arm_c = 0.0
    for qi, p in enumerate(qs):
        union = p["union"]
        if not union:
            continue
        docs_a = [slice_words(bodies[i]) for i in union]
        cand_names = [names[i] for i in union]

        # ---- Arm A: today's first-110-word slice --------------------------
        ta = time.time()
        qv = judge.query_vec(p["query"])
        sa = judge.score_docs(qv, docs_a, cand_names)
        t_arm_a += time.time() - ta
        order_a = order_from_scores(sa)
        rank_a = rank_of([cand_names[j] for j in order_a], p["targets"])
        # Best cosine any RELEVANT candidate got in each arm: the mechanism
        # check. If windowing improves a relevant chunk's cosine but the rank
        # still does not move, the null result is about headroom, not the idea.
        rel_set = set(p["rel_in_union"])
        rel_a_cos = max((float(sa[s]) for s, i in enumerate(union) if i in rel_set),
                        default=None)

        # ---- locator: potion over overlapping windows ---------------------
        tl = time.time()
        qp = ps.embed_ids(ps.encode(p["query"]))
        loc = ps.score_windows(qp, [bodies[i] for i in union], SLICE_WORDS)
        t_loc += time.time() - tl
        best_w = [w for (_, w, _) in loc]
        n_windows = [n for (_, _, n) in loc]

        # windows rebuilt only where a non-zero window won; window 0 IS the
        # Arm A slice, so the arms coincide exactly on short chunks.
        docs_b, moved = [], 0
        for slot, (i, w) in enumerate(zip(union, best_w)):
            if w == 0:
                docs_b.append(docs_a[slot])
            else:
                wins = ps.windows(bodies[i], SLICE_WORDS, WINDOW_OFFSETS)
                docs_b.append(slice_words(wins[w]))
                moved += 1

        tb = time.time()
        qvb = judge.query_vec(p["query"])
        sb = judge.score_docs(qvb, docs_b, cand_names)
        t_arm_b += time.time() - tb
        order_b = order_from_scores(sb)
        rank_b = rank_of([cand_names[j] for j in order_b], p["targets"])
        rel_b_cos = max((float(sb[s]) for s, i in enumerate(union) if i in rel_set),
                        default=None)
        # Which window the locator chose for each relevant candidate, and that
        # candidate's word count — together these say whether the answer text
        # the judge needs was inside window 0 at all.
        rel_windows = [
            {
                "slot": s,
                "chunk_idx": int(union[s]),
                "words": len(bodies[union[s]].split()),
                "n_windows": n_windows[s],
                "picked_window": best_w[s],
            }
            for s, i in enumerate(union)
            if i in rel_set
        ]

        # ---- Arm C (oracle window ceiling), only for long candidates ------
        # Default: C == A. With no long candidate, docs_c IS docs_a, so the
        # scores and the order are identical by construction — leaving rank_c
        # as None there would silently drop 9 queries from C's denominator.
        long_slots = [s for s, i in enumerate(union) if n_windows[s] > 1]
        rank_c = rank_a
        docs_c = list(docs_a)
        if long_slots:
            tc = time.time()
            win_texts, win_owner = [], []
            for s in long_slots:
                for w in ps.windows(bodies[union[s]], SLICE_WORDS, WINDOW_OFFSETS):
                    win_texts.append(slice_words(w))
                    win_owner.append(s)
            qvc = judge.query_vec(p["query"])
            # judge all windows of the long candidates in one batch
            vc = judge.embed([f"title: {cand_names[s]} | text: {t}"
                              for s, t in zip(win_owner, win_texts)])
            sc = np.array([float(np.dot(v, qvc)) for v in vc])
            # best window per slot, by f2llm (the oracle, not the locator)
            best_text = {}
            for (s, t), v in zip(zip(win_owner, win_texts), sc):
                if s not in best_text or v > best_text[s][0]:
                    best_text[s] = (v, t)
            for s, (v, t) in best_text.items():
                docs_c[s] = t
            sc_c = judge.score_docs(qvc, docs_c, cand_names)
            t_arm_c += time.time() - tc
            order_c = order_from_scores(sc_c)
            rank_c = rank_of([cand_names[j] for j in order_c], p["targets"])

        out.append({
            "idx": qi,
            "stratum": p["stratum"],
            "category": p["category"],
            "query": p["query"],
            "targets": p["targets"],
            "n_union": len(union),
            "rel_in_union": p["rel_in_union"],
            "best_rank_a": rank_a,
            "best_rank_b": rank_b,
            "best_rank_c": rank_c,
            "windows_moved": moved,
            "n_long_candidates": len(long_slots),
            "long_candidate_slots": long_slots,
            # The sharp question: is the chunk the query is SUPPOSED to find
            # longer than the slice? If not, windowing cannot change that
            # query's rank even in principle — the judge already reads the
            # whole relevant chunk.
            "rel_word_counts": [len(bodies[i].split()) for i in p["rel_in_union"]],
            "rel_has_long_chunk": any(
                len(bodies[i].split()) > SLICE_WORDS for i in p["rel_in_union"]
            ),
            "rel_a_cos": rel_a_cos,
            "rel_b_cos": rel_b_cos,
            "rel_windows": rel_windows,
        })
        with open(a.out, "w") as f:
            json.dump({"pools": a.pools, "records": out,
                       "timings_s": {"arm_a": t_arm_a, "arm_b": t_arm_b,
                                     "locator": t_loc, "arm_c": t_arm_c}},
                      f, indent=1)
        print(
            f"[{qi:2d}] a={rank_a} b={rank_b} c={rank_c} moved={moved} "
            f"long={len(long_slots)} {p['query'][:52]!r}",
            file=sys.stderr,
        )

    print(
        f"done {len(out)} queries | arm_a {t_arm_a:.2f}s arm_b {t_arm_b:.2f}s "
        f"locator {t_loc:.3f}s arm_c {t_arm_c:.2f}s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
