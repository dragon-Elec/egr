#!/usr/bin/env python3
"""Generate query expansions for stage 1. Pre-registered in PREREG_QEXPAND.md.

Three arms, all producing EXTRA TOKENS to append to the stage-1 query:

  E-static  k=20 nearest table tokens per salient query token (potion space)
  E-hs1     corpus-derived vocabulary ranked by hs1 zero-shot on
            (query, "code context containing {token}")
  E-both    union of the two, capped

The expansion is generated ONCE per query and written to JSON, so the arms are
reproducible and the tokens can be printed for inspection without re-running a
model.

Vocabulary for E-hs1 is extracted FROM THE CORPUS (identifier-ish tokens,
`[A-Za-z_][A-Za-z0-9_]{2,}`, ranked by potion frequency) — not an external
wordlist. Any deviation from that would make the arm unreproducible.
"""
import argparse
import collections
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(EGR, "bench/window-locator"))
sys.path.insert(0, os.path.join(EGR, "bench/locator-rust"))

K_NEAREST = 20
STATIC_TOKENS = 30
HS1_TOKENS = 30
BOTH_CAP = 50
MAX_SALIENT = 8
VOCAB_SIZE = 5000

STOP = set("""a an the of to in for on at by with from and or is are was were be been
being this that these those it its as into over under about after before how
what which who whom when where why do does did done can could should would may
might must will shall you your we our they their he she his her not no nor but
if then than so such very more most other some any all each every both few
many much own same too also just only""".split())

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def salient_tokens(query, tok, limit=MAX_SALIENT):
    """Query tokens worth expanding: not stopwords, known to the table, deduped."""
    out, seen = [], set()
    for t in IDENT.findall(query.lower()):
        if t in STOP or t in seen:
            continue
        if tok.token_to_id(t) is None:
            continue
        seen.add(t)
        out.append(t)
        if len(out) >= limit:
            break
    return out


def e_static(query, tok, table, k=K_NEAREST, cap=STATIC_TOKENS, cache=None):
    """k-nearest table tokens per salient token, in potion vector space."""
    sal = salient_tokens(query, tok)
    if not sal:
        return [], sal
    inv = {v: kk for kk, v in tok.get_vocab().items()}
    # The table norm vector is 63,457 floats and is IDENTICAL for every query
    # and every salient token. Recomputing it per token costs 8 x 63k x 256
    # ops per query; the first version of this did exactly that and the CoREB
    # sweep timed out at 57/120 queries. Compute once, pass in.
    if cache is not None and "norms" in cache:
        norms = cache["norms"]
    else:
        norms = np.linalg.norm(table, axis=1) + np.float32(1e-32)
        if cache is not None:
            cache["norms"] = norms
    picked, seen = [], set(sal)
    for s in sal:
        sid = tok.token_to_id(s)
        if sid is None or sid >= len(table):
            continue
        # Normalize the query row the same way the locator does.
        qv = table[sid].astype(np.float32)
        n = np.linalg.norm(qv) + np.float32(1e-32)
        qv = qv / n
        sims = (table @ qv) / norms
        order = np.argsort(-sims)[: k + 1]
        added = 0
        for idx in order:
            tok_s = inv.get(int(idx))
            if not tok_s or tok_s in seen or not IDENT.fullmatch(tok_s):
                continue
            seen.add(tok_s)
            picked.append(tok_s)
            added += 1
            if added >= k:
                break
    return picked[:cap], sal


def corpus_vocab(chunks, tok, size=VOCAB_SIZE):
    """Identifier-ish corpus tokens ranked by POTION FREQUENCY."""
    freq = collections.Counter()
    for c in chunks:
        for t in IDENT.findall(c["body"]):
            if tok.token_to_id(t) is not None:
                freq[t] += 1
    return [t for t, _ in freq.most_common(size)]


def e_hs1(query, vocab, judge, cap=HS1_TOKENS):
    """Rank the corpus vocabulary by hs1 zero-shot on a code-context template."""
    pairs = [(query, f"code context containing {t}") for t in vocab]
    sc = judge.score_pairs(pairs, "expand")
    order = sorted(range(len(vocab)), key=lambda i: -sc[i])
    return [vocab[i] for i in order[:cap]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["probe", "coreb"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--intra", type=int, default=6)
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
    table = potion.table

    # ---- corpora -------------------------------------------------------
    if a.corpus == "probe":
        pools = json.load(open(os.path.join(HERE, "pools.json")))
        queries = [p["query"] for p in pools["pools"]]
        chunks = pools["chunks"]
    else:
        from coreb_gate import load_coreb
        qs, rel, docs, needed = load_coreb(120)
        queries = [q["query"] for q in qs]
        chunks = [{"body": docs[d]["code"]} for d in sorted(needed) if d in docs]
    print(f"{a.corpus}: {len(queries)} queries, {len(chunks)} corpus chunks",
          file=sys.stderr)

    vocab = corpus_vocab(chunks, potion.tok)
    print(f"E-hs1 vocabulary: {len(vocab)} corpus tokens; sample {vocab[:10]}",
          file=sys.stderr)

    # RESUME: the E-hs1 arm costs ~15 s per query (711 vocab pairs, each padded
    # to the query length), so a 120-query corpus is ~30 min. Two attempts were
    # killed by a 20-min timeout at 80/120. Re-doing finished queries costs
    # exactly as much as the first pass and buys nothing, so completed ones are
    # loaded from the partial output and skipped. This changes no result: a
    # skipped entry is byte-identical to what a fresh run would compute.
    out = []
    cache = {}
    done = {}
    if os.path.isfile(a.out):
        try:
            prev = json.load(open(a.out))
            if prev.get("corpus") == a.corpus:
                done = {r["idx"]: r for r in prev.get("expansions", [])}
                print(f"resuming: {len(done)} queries already expanded", file=sys.stderr)
        except (json.JSONDecodeError, KeyError):
            done = {}
    for i, q in enumerate(queries):
        if i in done:
            out.append(done[i])
            continue
        st, sal = e_static(q, potion.tok, table, cache=cache)
        hs = e_hs1(q, vocab, judge)
        both = list(dict.fromkeys(st + hs))[:BOTH_CAP]
        out.append({"idx": i, "query": q, "salient": sal,
                    "E-static": st, "E-hs1": hs, "E-both": both})
        json.dump({"artifact": judge.identity(), "corpus": a.corpus,
                   "k_nearest": K_NEAREST, "static_cap": STATIC_TOKENS,
                   "hs1_cap": HS1_TOKENS, "both_cap": BOTH_CAP,
                   "vocab_size": len(vocab), "vocab_source":
                   "corpus identifier-ish tokens ranked by potion frequency",
                   "expansions": out}, open(a.out, "w"), indent=1)
        print(f"[{i:3d}] static={len(st)} hs1={len(hs)} both={len(both)} "
              f"{q[:44]!r}", file=sys.stderr)

    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
