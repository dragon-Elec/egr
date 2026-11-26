#!/usr/bin/env python3
"""Score the query-expansion arms. Expansion JSON comes from expand_gen.py.

THE INVARIANT (pre-registered): only the STAGE-1 query changes.

  * `egr quick --fast` runs with the EXPANDED query -> the candidate union
  * hs1 then scores `(ORIGINAL_QUERY, body)` for those candidates

So expansion cannot leak into the judge's pairs, and a delta can only come from
a better pool. The real binary stays in charge of stage 1 (routing, BM25 quota,
union cap), which is why a win here would transfer to `src/` without re-deriving
anything.

Grades exactly like the banked runs: CoREB doc-group (the ranked chunk's file is
a rel=2 doc), probe by expected filename within the top 10.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(EGR, "bench/window-locator"))
sys.path.insert(0, os.path.join(EGR, "bench/locator-rust"))

K = 20            # ranking depth kept
ARMS = ("E-static", "E-hs1", "E-both", "off")


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


def run_fast(binary, query, tree, timeout=240):
    """Stage 1 only: the pool + bodies, no judge."""
    cmd = [binary, "quick", query, tree, "--json", "--k", str(K),
           "--detail", "full", "--fast", "--per-file", "100"]
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode != 0:
        return None
    try:
        d = json.loads(p.stdout)
    except json.JSONDecodeError:
        return None
    if "results" not in d:
        return None
    return [(r["path"], r.get("body", "")) for r in d["results"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["probe", "coreb"], required=True)
    ap.add_argument("--expansions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--intra", type=int, default=6)
    ap.add_argument("--binary",
                    default="/media/ray/data/scratch/egr-locator-target/release/egr")
    ap.add_argument("--tree", default="/media/ray/data/scratch/coreb-locator-tree")
    ap.add_argument("--example", type=int, default=-1)
    a = ap.parse_args()

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator
    from potion_static import PotionStatic

    POTION = f"{EGR}/models/potion"
    HS1 = f"{EGR}/models/hs-rerank-1"
    loc = MaxSimLocator(PotionStatic(f"{POTION}/model_int8.onnx",
                                     f"{POTION}/tok_onnx.json"))
    judge = Hs1(HS1, intra=a.intra)
    print(f"hs1 {judge.identity()}", file=sys.stderr)

    exp = {r["idx"]: r for r in json.load(open(a.expansions))["expansions"]}

    if a.corpus == "probe":
        pools = json.load(open(os.path.join(HERE, "pools.json")))
        pls = pools["pools"]
        chunks = pools["chunks"]
        # The probe corpus lives on disk; `--fast` over it is the same stage 1.
        tree = os.path.join(EGR, "probe/corpus")
        items = [(i, p["query"], pls[i]["targets"], None) for i, p in enumerate(pls)]
    else:
        from coreb_gate import load_coreb
        qs, rel, docs, needed = load_coreb(120)
        if not os.path.isdir(a.tree):
            from coreb_gate import write_tree
            write_tree(docs, needed, a.tree)
        tree = a.tree
        items = []
        for i, q in enumerate(qs):
            tg = {d for d, r in rel.get(q["query_id"], {}).items() if r == 2}
            if tg:
                items.append((i, q["query"], sorted(tg), q["query_id"]))

    hits = {k: {"found10": 0, "top1": 0, "n": 0} for k in ARMS}
    pairs = {k: 0 for k in ARMS}
    records = []
    started = time.time()

    def doc_of(path):
        base = os.path.basename(path)
        return base.rsplit(".", 1)[0] if a.corpus == "coreb" else base

    for idx, query, targets, qid in items:
        e = exp[idx]
        rec = {"idx": idx, "query": query, "targets": targets, "arms": {}}
        for arm in ARMS:
            if arm == "off":
                q_expanded = query
            else:
                toks = e.get(arm) or []
                q_expanded = query + " " + " ".join(toks) if toks else query
            got = run_fast(a.binary, q_expanded, tree)
            if got is None:
                rec["arms"][arm] = {"rank": None, "top1": False, "n_cand": 0,
                                    "error": "stage1 failed"}
                continue
            names = [doc_of(p) for p, _ in got]
            bodies = [b for _, b in got]
            tset = set(targets)
            rel_j = [j for j, n in enumerate(names) if n in tset]
            # hs1 reads the ORIGINAL query, always.
            sc = judge.score_pairs([(query, b) for b in bodies], f"{arm}/{idx}")
            pairs[arm] += len(bodies)
            order = sorted(range(len(sc)), key=lambda j: -sc[j])
            rank = next((pos for pos, j in enumerate(order, 1) if j in rel_j), None)
            t1 = bool(order and order[0] in rel_j)
            rec["arms"][arm] = {"rank": rank, "top1": t1, "n_cand": len(got),
                                "names": names[:K]}
            hits[arm]["n"] += 1
            hits[arm]["found10"] += bool(rank and rank <= 10)
            hits[arm]["top1"] += t1

        records.append(rec)
        if idx == a.example:
            print(f"\n{'='*70}\nEXPANSION EXAMPLE idx {idx}: {query[:80]!r}",
                  file=sys.stderr)
            print(f"  salient   : {e['salient']}", file=sys.stderr)
            for arm in ARMS[:3]:
                print(f"  {arm:9s}: {e.get(arm, [])[:16]}", file=sys.stderr)
            for arm in ARMS:
                print(f"    -> {arm:9s} rank={rec['arms'][arm]['rank']} "
                      f"ncand={rec['arms'][arm]['n_cand']}", file=sys.stderr)
            print("=" * 70 + "\n", file=sys.stderr)

        json.dump({"artifact": judge.identity(), "corpus": a.corpus, "k": K,
                   "records": records, "hits": hits, "pairs": pairs,
                   "max_pair_tokens": judge.max_pair_tokens},
                  open(a.out, "w"), indent=1)
        print(f"[{idx:3d}] " + " ".join(
            f"{arm}={rec['arms'][arm]['rank']}" for arm in ARMS), file=sys.stderr)

    secs = time.time() - started
    n = len(records)
    print(f"\ndone {n} q in {secs:.0f}s | max_pair {judge.max_pair_tokens}",
          file=sys.stderr)
    for arm in ARMS:
        h = hits[arm]
        lo, hi = wilson(h["found10"], h["n"])
        lo1, hi1 = wilson(h["top1"], h["n"])
        pq = pairs[arm] / max(h["n"], 1)
        print(f"  {arm:9s} found@10 {h['found10']:3d}/{h['n']} [{lo:.3f},{hi:.3f}] "
              f"top1 {h['top1']:3d}/{h['n']} [{lo1:.3f},{hi1:.3f}] pairs/q {pq:.1f}",
              file=sys.stderr)

    json.dump({"artifact": judge.identity(), "corpus": a.corpus, "k": K,
               "records": records, "hits": hits, "pairs": pairs,
               "seconds": round(secs, 1), "max_pair_tokens": judge.max_pair_tokens,
               "pairs_per_q": {k: pairs[k] / max(n, 1) for k in ARMS}},
              open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
