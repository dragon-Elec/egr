#!/usr/bin/env python3
"""Static-window -> hs1 arms over the committed probe pools.

THE CELL THIS CLOSES: "static locates the query-relevant window, the judge
scores it" has never been measured with hs1 as the judge. The only windowing
run (bench/window-locator, commit 399c531) used f2llm on an 11-line corpus
where nothing was ever cut, and both hs1 sweeps since then (v2 top-slice,
whole-chunk) had no window picker at all.

ARMS
  A      top-110-word slice -> hs1          (the shipped unit; REFERENCE)
  B110   potion picks 1 of 4 x 110w windows at offsets 0/55/110/165 -> hs1
  B220   potion picks 1 of 3 x 220w windows at offsets 0/110/220   -> hs1
  C110   ORACLE ceiling: hs1 scores EVERY 110w window, best wins (diagnostic)
  C220   ORACLE ceiling for 220w (diagnostic)
  WHOLE  reused from bench/quick-slice/arm1_hs1_whole.tsv — NOT re-run here.

WHY THE ORACLE ARMS EXIST (same reasoning as the old null's Arm C): if the
potion locator loses to A but the oracle wins, the picker is the problem; if
the oracle also does not move the ranking, windowing itself is not the lever.
That distinction is the difference between "try a better locator" and "stop".

RANKING RULE (bench/window-locator/metrics.py, unchanged): a query's
best_rank = rank of the first reranked candidate whose basename is in the
target list. `|`-alternatives are honoured via `targets` being a list — the
sweep2.py bug (comparing the joined "a|b" string) is not repeatable here
because targets are split in make_pools.read_queries().

One model session per process: potion is a numpy table, hs1 is the only ORT
session. f2llm is never loaded.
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

SLICE = 110                      # src/quick/mod.rs SLICE_WORDS
OFF_110 = (0, 55, 110, 165)      # 4 x 110w, ~55w stride
OFF_220 = (0, 110, 220)          # 3 x 220w, ~110w stride
POTION = f"{EGR}/models/potion"
HS1 = f"{EGR}/models/hs-rerank-1"


def slice_words(body, n=SLICE):
    """src/quick/mod.rs slice_words: first n whitespace words joined by ' '."""
    return " ".join(body.split()[:n])


def windows(body, width, offsets):
    """Overlapping `width`-word windows; a short chunk yields exactly one."""
    words = body.split()
    if len(words) <= width:
        return [" ".join(words)] if words else [""]
    out = []
    for off in offsets:
        if off >= len(words):
            break
        out.append(" ".join(words[off:off + width]))
    return out


def order_of(scores):
    # Stable: ties keep candidate order, matching egr's (cosine, static order).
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
    ap.add_argument("--arms", default="A,B110,B220,C110,C220")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()
    arms = set(a.arms.split(","))

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    from judge_hs1 import Hs1
    from potion_static import PotionStatic

    t0 = time.time()
    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    t_potion = time.time() - t0
    t0 = time.time()
    judge = Hs1(HS1, intra=a.intra)
    t_judge = time.time() - t0
    ident = judge.identity()
    print(f"load: potion table {t_potion:.2f}s, hs1 session {t_judge:.2f}s", file=sys.stderr)
    print(f"artifact: {ident}", file=sys.stderr)
    print(f"pools: {a.pools} ({len(pools)} queries, {len(chunks)} chunks)", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    records = []
    t_arm = {k: 0.0 for k in ("A", "B110", "B220", "C110", "C220", "loc110", "loc220")}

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
            "category": p["category"],
            "query": p["query"],
            "targets": targets,
            "n_union": len(union),
            "rel_in_union": p["rel_in_union"],
            "rel_word_counts": [len(bodies[i].split()) for i in p["rel_in_union"]],
        }

        # ---- Arm A: the shipped first-110-word slice ----------------------
        t = time.time()
        docs_a = [slice_words(b) for b in cand_bodies]
        sa = judge.score_pairs([(p["query"], d) for d in docs_a], f"armA/{qi}")
        t_arm["A"] += time.time() - t
        oa = order_of(sa)
        rec["rank_A"] = rank_of(oa, cand_names, targets)
        rec["rel_logit_A"] = max(
            (float(sa[s]) for s, i in enumerate(union) if i in rel_set), default=None
        )

        # ---- locators + arms B / C, per width -----------------------------
        for width, offsets, tag in ((110, OFF_110, "110"), (220, OFF_220, "220")):
            bkey, ckey, lkey = f"B{tag}", f"C{tag}", f"loc{tag}"
            # static picks the best window per candidate (numpy potion)
            t = time.time()
            qp = potion.embed_ids(potion.encode(p["query"]))
            win_texts, owner = [], []
            per_cand = []
            for s, b in enumerate(cand_bodies):
                ws = windows(b, width, offsets)
                per_cand.append(len(ws))
                for wi, w in enumerate(ws):
                    win_texts.append(w)
                    owner.append((s, wi))
            vecs = potion.embed_batch_ids(potion.encode_batch(win_texts))
            sims = vecs @ qp
            best = {}
            for (s, wi), sc in zip(owner, sims):
                cur = best.get(s)
                if cur is None or sc > cur[0]:   # strict: earliest window wins ties
                    best[s] = (float(sc), wi)
            t_arm[lkey] += time.time() - t

            docs_b = []
            picked = []
            for s in range(len(cand_bodies)):
                wi = best[s][1]
                ws = windows(cand_bodies[s], width, offsets)
                docs_b.append(ws[wi])
                picked.append({"slot": s, "window": wi, "offset": offsets[wi] if wi < len(offsets) else 0,
                               "n_windows": per_cand[s],
                               "words": len(ws[wi].split())})

            t = time.time()
            if bkey in arms:
                sb = judge.score_pairs([(p["query"], d) for d in docs_b], f"{bkey}/{qi}")
                ob = order_of(sb)
                rec[f"rank_{bkey}"] = rank_of(ob, cand_names, targets)
                rec[f"rel_logit_{bkey}"] = max(
                    (float(sb[s]) for s, i in enumerate(union) if i in rel_set), default=None
                )
                rec[f"picked_{bkey}"] = [pk for s, pk in enumerate(picked) if union[s] in rel_set]
            t_arm[bkey] += time.time() - t

            if ckey in arms:
                # ORACLE: judge every window, keep the best per candidate.
                t = time.time()
                pairs = [(p["query"], w) for w in win_texts]
                sc = judge.score_pairs(pairs, f"{ckey}/{qi}")
                # best window per slot, by hs1 itself (the oracle, not the locator)
                best_hs1 = {}
                for pos, ((s, wi), v) in enumerate(zip(owner, sc)):
                    cur = best_hs1.get(s)
                    if cur is None or v > cur[0]:
                        best_hs1[s] = (float(v), win_texts[pos])
                docs_c = [best_hs1[s][1] for s in range(len(cand_bodies))]
                sc2 = judge.score_pairs([(p["query"], d) for d in docs_c], f"{ckey}c/{qi}")
                oc = order_of(sc2)
                rec[f"rank_{ckey}"] = rank_of(oc, cand_names, targets)
                rec[f"rel_logit_{ckey}"] = max(
                    (float(sc2[s]) for s, i in enumerate(union) if i in rel_set), default=None
                )
                t_arm[ckey] += time.time() - t

        # ---- was the ANSWER inside the window the locator gave the judge? --
        for tag in ("110", "220"):
            key = f"picked_B{tag}"
            if key not in rec:
                continue
            checks = []
            for pk in rec[key]:
                s = pk["slot"]
                ci = union[s]
                w = windows(bodies[ci], int(tag), OFF_110 if tag == "110" else OFF_220)[pk["window"]]
                # An answer "survives" if the window is not a truncation at all
                # (whole chunk <= width) or if the window covers the chunk tail
                # where log answers live.
                checks.append({
                    "chunk": ci,
                    "name": names[ci],
                    "chunk_words": len(bodies[ci].split()),
                    "window_words": len(w.split()),
                    "window_is_whole_chunk": len(bodies[ci].split()) <= int(tag),
                    "window_tail_offset": pk["offset"],
                })
            rec[f"rel_window_{tag}"] = checks

        records.append(rec)
        with open(a.out, "w") as f:
            json.dump({
                "pools": a.pools,
                "artifact": ident,
                "arms": sorted(arms),
                "windows": {"110": list(OFF_110), "220": list(OFF_220)},
                "records": records,
                "timings_s": t_arm,
                "max_pair_tokens": judge.max_pair_tokens,
                "n_pairs": judge.n_pairs,
            }, f, indent=1)
        print(
            f"[{qi:2d}] A={rec.get('rank_A')} B110={rec.get('rank_B110')} "
            f"B220={rec.get('rank_B220')} C110={rec.get('rank_C110')} "
            f"C220={rec.get('rank_C220')} relwc={rec['rel_word_counts']} "
            f"{p['query'][:44]!r}",
            file=sys.stderr,
        )

    print(
        f"done {len(records)} queries | " + " ".join(f"{k}={v:.2f}s" for k, v in t_arm.items())
        + f" | pairs={judge.n_pairs} max_pair_tokens={judge.max_pair_tokens}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
