#!/usr/bin/env python3
"""Whole-file judge-input arms: judge text BEYOND the chunker cap.

The unmeasured region. Every prior width result sits below ~510 tokens (slices
110-400 words, whole-chunk, 256-token packing). These arms hand hs1 the PARENT
FILE.

  W1 whole-file  the file's chunks concatenated in order with "\\n".
                 Above 2048 tokens -> fall back to today's shipped text.
  W2 head-2048   the first 2048 tokens of the ordered file, uniform, no fallback.

THE CEILING IS ENFORCED HERE, NOT BY THE JUDGE. `judge_hs1.py` encodes and runs
whatever it is given; the shipped path enforces `limits::DEFAULT_TOKEN_LIMIT`
(2048) inside `infer::score_all`. Measuring past a guard the binary actually
applies would measure a configuration that cannot ship, so this harness
truncates the pair to 2048 tokens the same way and RECORDS each cut — a silent
truncation is the failure mode `limits.rs` exists to prevent.

Pre-registered in PREREG_WHOLEFILE.md (commit 3bcc386) before any number.
"""
import argparse
import bisect
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(EGR, "bench/window-locator"))
sys.path.insert(0, os.path.join(EGR, "bench/locator-rust"))

TOKEN_LIMIT = 2048   # limits::DEFAULT_TOKEN_LIMIT — the shipped guard


def token_prefix(body, n_tokens, loc):
    """First `n_tokens` tokens of `body`, cut at a WORD boundary.

    Word-aligned because every other arm judges word-whole text (slice_words,
    the pack spans): a half-word would score differently for a reason that is
    not the arm.
    """
    ids, offs = loc.encode_kept(body)
    if len(ids) <= n_tokens or not offs:
        return body
    cut = offs[n_tokens - 1][1]
    while cut < len(body) and not body[cut].isspace():
        cut += 1
    return body[:cut]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["probe", "coreb"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--example", type=int, default=-1)
    ap.add_argument("--intra", type=int, default=6)
    ap.add_argument("--binary",
                    default="/media/ray/data/scratch/egr-locator-target/release/egr")
    ap.add_argument("--tree", default="/media/ray/data/scratch/coreb-locator-tree")
    a = ap.parse_args()

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator
    from potion_static import PotionStatic

    POTION = f"{EGR}/models/potion"
    HS1 = f"{EGR}/models/hs-rerank-1"
    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    judge = Hs1(HS1, intra=a.intra)
    print(f"hs1 {judge.identity()}", file=sys.stderr)

    # ---- build the per-query work list --------------------------------
    if a.corpus == "probe":
        pools = json.load(open(os.path.join(HERE, "pools.json")))
        chunks, pls = pools["chunks"], pools["pools"]
        # whole-file text = that file's chunks, in file order as stored
        ftext = {}
        for c in chunks:
            ftext.setdefault(c["path"], []).append(c["body"])
        ftext = {f: "\n".join(v) for f, v in ftext.items()}
        work = []
        for qi, p in enumerate(pls):
            union = p["union"]
            if not union:
                continue
            names = [os.path.basename(chunks[i]["path"]) for i in union]
            files = [ftext[chunks[i]["path"]] for i in union]
            shipped = [chunks[i]["body"] for i in union]
            work.append((qi, p["query"], names, files, shipped, p["targets"],
                         [chunks[i]["body"] for i in union]))
    else:
        from coreb_gate import load_coreb
        queries, rel, docs, needed = load_coreb(a.limit or 120)
        if not os.path.isdir(a.tree):
            from coreb_gate import write_tree
            write_tree(docs, needed, a.tree)
        work = []
        for qi, q in enumerate(queries):
            targets = {d for d, r in rel.get(q["query_id"], {}).items() if r == 2}
            if not targets:
                continue
            cmd = [a.binary, "quick", q["query"], a.tree, "--json", "--k", "20",
                   "--detail", "full", "--fast", "--per-file", "100"]
            env = dict(os.environ)
            env.pop("ORT_DYLIB_PATH", None)
            import subprocess
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=240, env=env)
            if pr.returncode != 0:
                continue
            d = json.loads(pr.stdout)
            if "results" not in d:
                continue
            names = [os.path.basename(r["path"]).rsplit(".", 1)[0] for r in d["results"]]
            bodies = [r.get("body", "") for r in d["results"]]
            # one doc == one file in this tree, so whole-file == that doc
            work.append((qi, q["query"], names, bodies, bodies, targets, bodies))

    if a.limit:
        work = work[: a.limit]
    print(f"{a.corpus}: {len(work)} queries", file=sys.stderr)

    ARMS = ("W1", "W2")
    ranks = {k: [] for k in ARMS}
    top1 = {k: [] for k in ARMS}
    fb = {"W1": 0, "W1_total": 0, "truncated": {k: 0 for k in ARMS}}
    pairs = {k: 0 for k in ARMS}
    records = []
    started = time.time()

    for qi, query, names, filetexts, shipped, targets, bodies in work:
        rel_j = [j for j, n in enumerate(names) if n in targets]
        rec = {"idx": qi, "query": query, "names": names,
               "targets": sorted(targets), "n_cand": len(names), "arms": {}}
        # query token cost, so the ceiling arithmetic matches limits::score_all
        q_tok = len(judge.tok.encode(query).ids)

        texts = {"W1": [], "W2": []}
        for j, ft in enumerate(filetexts):
            ids, _ = loc.encode_kept(ft)
            n = len(ids)
            # W2: first 2048 tokens, uniform.
            texts["W2"].append(token_prefix(ft, TOKEN_LIMIT, loc))
            # W1: whole file while it fits; else today's shipped text.
            fb["W1_total"] += 1
            if n <= TOKEN_LIMIT:
                texts["W1"].append(ft)
            else:
                fb["W1"] += 1
                texts["W1"].append(shipped[j])

        for arm in ARMS:
            # Enforce the SHIPPED ceiling on the pair: query + doc + 3 specials.
            budget_doc = max(TOKEN_LIMIT - q_tok - 3, 16)
            cut = 0
            final = []
            for t in texts[arm]:
                ids, _ = loc.encode_kept(t)
                if len(ids) > budget_doc:
                    final.append(token_prefix(t, budget_doc, loc))
                    cut += 1
                else:
                    final.append(t)
            if cut:
                fb["truncated"][arm] += cut
            sc = judge.score_pairs([(query, t) for t in final], f"{arm}/{qi}")
            pairs[arm] += len(final)
            order = sorted(range(len(sc)), key=lambda j: -sc[j])
            rank = next((pos for pos, j in enumerate(order, 1) if j in rel_j), None)
            ranks[arm].append(rank)
            top1[arm].append(bool(order and order[0] in rel_j))
            rec["arms"][arm] = {"rank": rank, "top1": bool(order and order[0] in rel_j),
                                "cut": cut}

        records.append(rec)
        if qi == a.example:
            print(f"\n{'='*70}\nWHOLEFILE EXAMPLE idx {qi}: {query[:80]!r}", file=sys.stderr)
            for arm in ARMS:
                print(f"\n {arm}: rank={rec['arms'][arm]['rank']} "
                      f"cut={rec['arms'][arm]['cut']}", file=sys.stderr)
                if rel_j:
                    t = texts[arm][rel_j[0]]
                    ids, _ = loc.encode_kept(t)
                    print(f"  target {names[rel_j[0]]}: {len(ids)} tokens, "
                          f"head={t[:220]!r}", file=sys.stderr)
            print("=" * 70 + "\n", file=sys.stderr)

        json.dump({"artifact": judge.identity(), "corpus": a.corpus,
                   "token_limit": TOKEN_LIMIT, "records": records,
                   "fallbacks_W1": fb["W1"], "candidates_W1": fb["W1_total"],
                   "truncated": fb["truncated"], "pairs": pairs,
                   "max_pair_tokens": judge.max_pair_tokens},
                  open(a.out, "w"), indent=1)
        print(f"[{qi:3d}] cands={len(names)} " +
              " ".join(f"{arm}={rec['arms'][arm]['rank']}" for arm in ARMS),
              file=sys.stderr)

    secs = time.time() - started
    print(f"\ndone {len(records)} q in {secs:.0f}s | pairs {pairs} | "
          f"max_pair {judge.max_pair_tokens} | W1 fallbacks "
          f"{fb['W1']}/{fb['W1_total']} | truncated {fb['truncated']}", file=sys.stderr)
    for arm in ARMS:
        r = [x for x in ranks[arm] if x is not None]
        n = len(r)
        print(f"  {arm}: found@10 {sum(1 for x in r if x<=10)}/{n} "
              f"top1 {sum(top1[arm])}/{n}", file=sys.stderr)

    json.dump({"artifact": judge.identity(), "corpus": a.corpus,
               "token_limit": TOKEN_LIMIT, "records": records,
               "fallbacks_W1": fb["W1"], "candidates_W1": fb["W1_total"],
               "truncated": fb["truncated"], "pairs": pairs,
               "seconds": round(secs, 1),
               "max_pair_tokens": judge.max_pair_tokens},
              open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
