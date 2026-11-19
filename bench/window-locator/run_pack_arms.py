#!/usr/bin/env python3
"""Run the budget-packing arms over the probe pools. One hs1 session.

ARMS (pre-registered in PREREG_PACK.md):
  P1-32 / P1-64   pack-free     — top windows by MaxSim under a unique-token budget
  P2-32 / P2-64   head-anchored — the first window is always in, then top-up

Short candidates (chunk fits one window) keep the SHIPPED 110-word slice, the
same rule the `pick` arms used, so any delta is attributable to packing.

Usage:
  python3 run_pack_arms.py --pools ... --out ... [--limit 1] [--example]
"""
import argparse
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

POTION = f"{EGR}/models/potion"
HS1 = f"{EGR}/models/hs-rerank-1"
GRIDS = ((32, 16), (64, 32))
ARMS = ("P1", "P2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--example", type=int, default=-1,
                    help="query index to print a full pack breakdown for")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator
    from potion_static import PotionStatic
    from pack import merge_ranges, pack_text, select, token_windows_with_ranges
    from slice_width import slice_words

    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    toks = [len(loc.encode_kept(b)[0]) for b in bodies]
    n512 = sum(1 for x in toks if x == 512)
    print(f"chunk tokens max={max(toks)} median={int(st.median(toks))} n512={n512}",
          file=sys.stderr)
    if n512 and max(toks) > 512:
        print("FAIL: baked 512 cap — the tokenizer was truncated", file=sys.stderr)
        return 1

    judge = Hs1(HS1, intra=a.intra)
    print(f"hs1 {judge.identity()}", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    records = []
    t_arm = {f"{arm}-{span}": 0.0 for arm in ARMS for span, _ in GRIDS}
    pairs = {f"{arm}-{span}": 0 for arm in ARMS for span, _ in GRIDS}

    for qi, p in enumerate(qs):
        union = p["union"]
        if not union:
            continue
        cand_names = [names[i] for i in union]
        cand_bodies = [bodies[i] for i in union]
        rec = {"idx": qi, "stratum": p["stratum"], "query": p["query"],
               "targets": p["targets"], "names": cand_names,
               "rel_in_union": p["rel_in_union"], "n_union": len(union),
               "budget": a.budget, "arms": {}}

        texts_for_example = {}
        for span, stride in GRIDS:
            t = time.time()
            # Score once per grid, reuse for both arms.
            per_cand = []      # list of dicts, one per candidate
            for s, body in enumerate(cand_bodies):
                wins = token_windows_with_ranges(body, span, stride, loc)
                qm, _ = loc._matrix(p["query"])
                dm, offs = loc._matrix(body)
                if len(wins) == 1 or len(dm) <= span:
                    per_cand.append({"short": True, "text": slice_words(body, 110),
                                     "wins": wins, "scores": [0.0], "offs": offs})
                    continue
                spans = [(w[3], w[4]) for w in wins]
                sc = loc.score_spans(qm, dm, spans, rule="mean")
                per_cand.append({"short": False, "wins": wins,
                                 "scores": [float(x) for x in sc], "offs": offs,
                                 "body": body})

            for arm in ARMS:
                texts, meta = [], []
                for s, c in enumerate(per_cand):
                    if c["short"]:
                        texts.append(c["text"])
                        meta.append({"short": True, "kept_tokens": None,
                                     "spans": 0, "windows": 1, "head": True})
                        continue
                    chosen, uniq, merged = select(
                        c["scores"], c["wins"], a.budget,
                        head_anchored=(arm == "P2"))
                    txt = pack_text(c["body"], c["offs"], merged)
                    texts.append(txt)
                    head_inc = any(lo == 0 for lo, _ in merged)
                    meta.append({"short": False, "kept_tokens": uniq,
                                 "spans": len(merged), "windows": len(chosen),
                                 "n_windows": len(c["wins"]), "head": head_inc,
                                 "merged": merged})
                texts_for_example[f"{arm}-{span}"] = list(texts)
                t1 = time.time()
                sc = judge.score_pairs([(p["query"], tx) for tx in texts],
                                       f"{arm}{span}/{qi}")
                t_arm[f"{arm}-{span}"] += (time.time() - t1)
                pairs[f"{arm}-{span}"] += len(texts)
                order = sorted(range(len(sc)), key=lambda j: -sc[j])
                rank = next((pos for pos, j in enumerate(order, 1)
                             if cand_names[j] in p["targets"]), None)
                rel = [j for j, n in enumerate(cand_names) if n in p["targets"]]
                rec["arms"][f"{arm}-{span}"] = {
                    "rank": rank,
                    "rel_logit": max((float(sc[j]) for j in rel), default=None),
                    "meta": meta,
                    "logits": [float(x) for x in sc],
                }
            t_arm[f"P1-{span}"] += 0  # timing already accumulated per arm above

        records.append(rec)
        json.dump({"artifact": judge.identity(), "budget": a.budget,
                   "grids": [list(g) for g in GRIDS], "separator": "\n…\n",
                   "records": records, "timings_s": t_arm, "pairs": pairs,
                   "max_pair_tokens": judge.max_pair_tokens},
                  open(a.out, "w"), indent=1)
        # ---- the mandatory printed example -------------------------------
        if qi == a.example:
            print("\n" + "=" * 70, file=sys.stderr)
            print(f"PACK EXAMPLE — query {qi}: {p['query']!r}", file=sys.stderr)
            print(f"targets: {p['targets']}", file=sys.stderr)
            for arm in ARMS:
                for span, _stride in GRIDS:
                    k = f"{arm}-{span}"
                    m = rec["arms"][k]["meta"]
                    print(f"\n  {k} (grid {span}, budget {a.budget}):", file=sys.stderr)
                    for s, mm in enumerate(m):
                        if mm["short"]:
                            print(f"    {cand_names[s]:<18} SHORT -> shipped slice",
                                  file=sys.stderr)
                            continue
                        print(f"    {cand_names[s]:<18} windows={mm['n_windows']} "
                              f"selected={mm['windows']} kept_tokens={mm['kept_tokens']} "
                              f"spans={mm['spans']} head={mm['head']} "
                              f"merged={mm['merged']}", file=sys.stderr)
                    rel = [j for j, n in enumerate(cand_names) if n in p["targets"]]
                    if rel and not m[rel[0]]["short"]:
                        txt = texts_for_example[k][rel[0]]
                        print(f"\n    --- packed text ({cand_names[rel[0]]}), "
                              f"source-order check ---", file=sys.stderr)
                        print("    " + txt.replace("\n", "\n    ")[:1400], file=sys.stderr)
                        print(f"    --- end (kept {m[rel[0]]['kept_tokens']} tokens, "
                              f"{m[rel[0]]['spans']} spans) ---", file=sys.stderr)
            print("=" * 70 + "\n", file=sys.stderr)

        print(f"[{qi:2d}] " + " ".join(
            f"{k}={rec['arms'][k]['rank']}" for k in sorted(rec["arms"]))
            + f" {p['query'][:36]!r}", file=sys.stderr)

        # ---- the mandatory printed example -------------------------------
        if qi == a.example:
            print("\n" + "=" * 70, file=sys.stderr)
            print(f"PACK EXAMPLE — query {qi}: {p['query']!r}", file=sys.stderr)
            print(f"targets: {p['targets']}", file=sys.stderr)
            for arm in ARMS:
                for span, stride in GRIDS:
                    k = f"{arm}-{span}"
                    m = rec["arms"][k]["meta"]
                    print(f"\n  {k} (grid {span}/{stride}, budget {a.budget}):",
                          file=sys.stderr)
                    for s, mm in enumerate(m):
                        if mm["short"]:
                            print(f"    {cand_names[s]:<18} SHORT -> shipped slice",
                                  file=sys.stderr)
                            continue
                        print(f"    {cand_names[s]:<18} windows={mm['n_windows']} "
                              f"selected={mm['windows']} kept_tokens={mm['kept_tokens']} "
                              f"spans={mm['spans']} head={mm['head']} "
                              f"merged={mm['merged']}", file=sys.stderr)
                    # print one packed text end to end, from the target candidate
                    rel = [j for j, n in enumerate(cand_names) if n in p["targets"]]
                    if rel and not m[rel[0]]["short"]:
                        j = rel[0]
                        body = bodies[union[j]]
                        _, offs = loc._matrix(body)
                        chosen, uniq, merged = select(
                            [float(x) for x in
                             loc.score_spans(loc._matrix(p["query"])[0],
                                             loc._matrix(body)[0],
                                             [(w[3], w[4]) for w in
                                              token_windows_with_ranges(body, span, stride, loc)],
                                             rule="mean")],
                            token_windows_with_ranges(body, span, stride, loc),
                            a.budget, head_anchored=(arm == "P2"))
                        txt = pack_text(body, offs, merged)
                        print(f"\n    --- packed text ({cand_names[j]}), source-order "
                              f"check ---", file=sys.stderr)
                        print("    " + txt.replace("\n", "\n    ")[:1400], file=sys.stderr)
                        print(f"    --- end (kept {uniq} tokens, {len(merged)} spans) ---",
                              file=sys.stderr)
            print("=" * 70 + "\n", file=sys.stderr)

    print(f"done {len(records)} q | pairs {pairs} | max_pair "
          f"{judge.max_pair_tokens} | " +
          " ".join(f"{k}={v:.0f}s" for k, v in t_arm.items() if v),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
