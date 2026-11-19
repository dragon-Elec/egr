#!/usr/bin/env python3
"""Budget packing at 256 tokens on CoREB — the first test where the budget BINDS.

Pre-registered in `PREREG_PACK_COREB.md` (commit 04f3324) before any number.

Protocol is `bench/locator-rust/coreb_gate.py`'s, reused deliberately:

  * same 120-query sample — first `language_constraint == "none"` in file order
  * same 900-doc tree construction (the 120 queries' qrels docs + top-up)
  * same doc-group metric: a hit at rank k when the chunk at rank k belongs to a
    rel=2 document
  * baseline is the BANKED `off` arm (103/120 found@10, 64/120 top1) — not re-run

WHAT CHANGES: the judged text per candidate. Candidates come from
`egr quick --fast` (the same union the baseline ranked, obtained without loading
a judge), and each is judged once on either its packed 256-token selection
(P1/P2) or — for a candidate that fits one window — the shipped 110-word slice.

One hs1 session for both arms.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)                                  # judge_hs1, pack, ...
sys.path.insert(0, os.path.join(EGR, "bench/window-locator"))  # potion_static, locator_maxsim
sys.path.insert(0, os.path.join(EGR, "bench/locator-rust"))    # coreb_gate

RELEASE = os.path.join(EGR, "bench/coreb/release_v2603")
SPAN, STRIDE = 32, 16
BUDGET = 256
K = 20          # ranking depth kept; found@10 only needs 10, top1 needs 1


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--budget", type=int, default=BUDGET)
    ap.add_argument("--binary", default="/media/ray/data/scratch/egr-locator-target/release/egr")
    ap.add_argument("--tree", default="/media/ray/data/scratch/coreb-locator-tree")
    ap.add_argument("--example", type=int, default=-1)
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()

    # EXACT reuse of the gate's sampling: same function, same arguments.
    # Imported from bench/locator-rust by module name; that path is on sys.path
    # above so the SAME load_coreb (and therefore the SAME query sample) runs.
    from coreb_gate import load_coreb, write_tree

    queries, rel, docs, needed = load_coreb(a.limit)
    if not os.path.isdir(a.tree):
        write_tree(docs, needed, a.tree)
    print(f"coreb: {len(queries)} queries, tree {a.tree}", file=sys.stderr)

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator
    from potion_static import PotionStatic
    from pack import pack_text, select, token_windows_with_ranges
    from slice_width import slice_words

    POTION = f"{EGR}/models/potion"
    HS1 = f"{EGR}/models/hs-rerank-1"
    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    judge = Hs1(HS1, intra=a.intra)
    print(f"hs1 {judge.identity()}", file=sys.stderr)

    ARMS = ("P1-256", "P2-256")
    hits = {k: {"found10": 0, "top1": 0, "n": 0} for k in ARMS}
    breakdown = {k: {"short": 0, "whole": 0, "compressed": 0, "bound": 0,
                     "kept": [], "spans": []} for k in ARMS}
    per_query = []
    pairs = {k: 0 for k in ARMS}
    started = time.time()

    def union_of(query):
        """The candidate set the baseline ranked: `quick --fast`, bodies included."""
        cmd = [a.binary, "quick", query, a.tree, "--json", "--k", str(K),
               "--detail", "full", "--fast", "--per-file", "100"]
        env = dict(os.environ)
        env.pop("ORT_DYLIB_PATH", None)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=240, env=env)
        if p.returncode != 0:
            return None
        try:
            d = json.loads(p.stdout)
        except json.JSONDecodeError:
            return None
        if "results" not in d:
            return None
        return [(r["path"], r.get("body", "")) for r in d["results"]]

    def doc_of(path):
        return os.path.basename(path).rsplit(".", 1)[0]

    for qi, q in enumerate(queries):
        targets = {d for d, r in rel.get(q["query_id"], {}).items() if r == 2}
        cands = union_of(q["query"])
        if not cands or not targets:
            continue
        names = [doc_of(p) for p, _ in cands]
        bodies = [b for _, b in cands]
        rel_j = [j for j, n in enumerate(names) if n in targets]
        rec = {"idx": qi, "query_id": q["query_id"], "n_cand": len(cands),
               "targets": sorted(targets), "arms": {}}

        texts_by_arm = {}
        for arm in ARMS:
            texts = []
            for b in bodies:
                wins = token_windows_with_ranges(b, SPAN, STRIDE, loc)
                if len(wins) <= 1:
                    texts.append(slice_words(b, 110))
                    breakdown[arm]["short"] += 1
                    continue
                qm, _ = loc._matrix(q["query"])
                dm, offs = loc._matrix(b)
                sc = loc.score_spans(qm, dm, [(w[3], w[4]) for w in wins], rule="mean")
                chosen, uniq, merged = select([float(x) for x in sc], wins, a.budget,
                                              head_anchored=(arm == "P2-256"))
                texts.append(pack_text(b, offs, merged))
                bd = breakdown[arm]
                bd["kept"].append(uniq)
                bd["spans"].append(len(merged))
                if len(chosen) == len(wins):
                    bd["whole"] += 1
                else:
                    bd["compressed"] += 1
                if uniq >= a.budget - 4:
                    bd["bound"] += 1
            texts_by_arm[arm] = texts
            sc = judge.score_pairs([(q["query"], tx) for tx in texts], f"{arm}/{qi}")
            pairs[arm] += len(texts)
            order = sorted(range(len(sc)), key=lambda j: -sc[j])
            rank = next((pos for pos, j in enumerate(order, 1) if j in rel_j), None)
            rec["arms"][arm] = {"rank": rank,
                                "top1": bool(order and order[0] in rel_j),
                                "rel_logit": max((float(sc[j]) for j in rel_j), default=None)}
            hits[arm]["n"] += 1
            hits[arm]["found10"] += bool(rank and rank <= 10)
            hits[arm]["top1"] += bool(order and order[0] in rel_j)

        per_query.append(rec)
        if qi == a.example:
            print(f"\n{'='*70}\nPACK EXAMPLE idx {qi}: {q['query'][:80]!r}", file=sys.stderr)
            print(f"targets {sorted(targets)}  candidates {len(cands)}", file=sys.stderr)
            for arm in ARMS:
                print(f"\n {arm}: " + " ".join(
                    f"{rec['arms'][arm][k]}" for k in ("rank", "top1")), file=sys.stderr)
                for j in rel_j[:2]:
                    print(f"  --- {names[j]} packed ---", file=sys.stderr)
                    print("  " + texts_by_arm[arm][j].replace("\n", "\n  ")[:900],
                          file=sys.stderr)
            print("=" * 70 + "\n", file=sys.stderr)

        json.dump({"artifact": judge.identity(), "budget": a.budget,
                   "grid": [SPAN, STRIDE], "k": K, "records": per_query,
                   "hits": hits, "pairs": pairs,
                   "max_pair_tokens": judge.max_pair_tokens},
                  open(a.out, "w"), indent=1)
        print(f"[{qi:3d}] cands={len(cands)} " + " ".join(
            f"{arm}={rec['arms'][arm]['rank']}" for arm in ARMS), file=sys.stderr)

    secs = time.time() - started
    print(f"\ndone {len(per_query)} q in {secs:.0f}s | pairs {pairs} | "
          f"max_pair {judge.max_pair_tokens}", file=sys.stderr)
    for arm in ARMS:
        h = hits[arm]
        lo, hi = wilson(h["found10"], h["n"])
        lo1, hi1 = wilson(h["top1"], h["n"])
        print(f"  {arm}: found@10 {h['found10']}/{h['n']} [{lo:.3f},{hi:.3f}]  "
              f"top1 {h['top1']}/{h['n']} [{lo1:.3f},{hi1:.3f}]", file=sys.stderr)
    json.dump({"artifact": judge.identity(), "budget": a.budget,
               "grid": [SPAN, STRIDE], "k": K, "records": per_query,
               "hits": hits, "pairs": pairs, "seconds": round(secs, 1),
               "max_pair_tokens": judge.max_pair_tokens,
               "breakdown": {k: {kk: (vv if not isinstance(vv, list) else
                                      {"median": sorted(vv)[len(vv)//2] if vv else 0,
                                       "max": max(vv) if vv else 0})
                                 for kk, vv in v.items()}
                             for k, v in breakdown.items()}},
              open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
