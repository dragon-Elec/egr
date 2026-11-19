#!/usr/bin/env python3
"""BM25 window selection, three arms, one hs1 session.

SELECTOR = sqlite3 FTS5 with `tokenize='porter unicode61'` — the same engine and
tokenizer `src/quick/fts.rs` uses, so a win here is portable to Rust with no new
dependency. Query form is `src/store/fts.rs`'s: every alphanumeric token quoted
as a PREFIX term and AND-joined. That means a window must contain ALL query
terms to score at all; the consequence is recorded in PREREG_BM25.md and
reported rather than silently "fixed" with an OR.

WINDOW GRID = 32 tokens / stride 16, IDENTICAL to the MaxSim lanes, regenerated
with `slice_width.plan_conditional` so the only variable is the selector.
hs1 logits for those exact windows are already in `bias_bank.json`; this lane
scores only the SELECTED texts (one per candidate per arm), which is why it
needs ~3x21x48 pairs rather than the 10k a full window bank would.
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

POTION = f"{EGR}/models/potion"
HS1 = f"{EGR}/models/hs-rerank-1"
SPAN = 32
PACK_TOKENS = 600


def fts_tokens(raw):
    """src/store/fts.rs fts_tokens(): alphanumeric + '_', case preserved."""
    out, cur = [], []
    for c in raw:
        if c.isalnum() or c == "_":
            cur.append(c)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def fts_query(raw):
    """src/store/fts.rs fts_query(): every token as a PREFIX term, AND-joined."""
    return " ".join(f'"{t}"*' for t in fts_tokens(raw))


def build_index(texts, tokenize="porter unicode61"):
    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE VIRTUAL TABLE w USING fts5(body, tokenize='{tokenize}')")
    db.executemany("INSERT INTO w(rowid, body) VALUES (?, ?)",
                   [(i + 1, t) for i, t in enumerate(texts)])
    return db


def bm25_scores(db, query, n, form="and"):
    """-bm25 per window; windows that do not match get -inf.

    form="and" — src/store/fts.rs's exact query: every token a PREFIX term,
    AND-joined. This is the REGISTERED form. It matches only a window that
    contains EVERY query token, which on this corpus is nothing (see
    PREREG_BM25.md and REPORT_BM25.md).
    form="or"  — the same prefix terms OR-joined. POST-HOC, added after the
    registered form degenerated; labelled as such everywhere. This is closer to
    what a BM25 selector in the literature actually does.
    """
    out = np.full(n, -np.inf)
    toks = fts_tokens(query)
    join = " AND " if form == "and" else " OR "
    fq = join.join(f'"{t}"*' for t in toks)
    if not fq:
        return out
    try:
        rows = db.execute(
            "SELECT rowid - 1, -bm25(w) FROM w WHERE w MATCH ? ORDER BY rank", (fq,)
        ).fetchall()
    except sqlite3.OperationalError:
        return out
    for i, s in rows:
        out[int(i)] = float(s)
    return out


def pack(texts, order, budget_tokens, tok_len):
    """Pack the best windows IN ORIGINAL TEXT ORDER up to a token budget.

    EviRerank's shape: selection is by score, but the text handed to the judge is
    reassembled in document order so it reads as prose rather than as a shuffled
    bag of fragments.
    """
    chosen, used = [], 0
    for i in order:
        n = tok_len(texts[i])
        if used + n > budget_tokens and chosen:
            break
        chosen.append(i)
        used += n
        if used >= budget_tokens:
            break
    if not chosen:
        chosen = [order[0]] if order else []
    return " ".join(texts[i] for i in sorted(chosen)), chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="1 = dry run")
    ap.add_argument("--form", choices=["and", "or"], default="and",
                    help="BM25 query form; 'and' is the registered one")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    bank = {r["idx"]: r for r in json.load(open(a.bank))["records"]}

    from judge_hs1 import Hs1
    from locator_maxsim import MaxSimLocator
    from potion_static import PotionStatic
    from slice_width import plan_conditional

    potion = PotionStatic(f"{POTION}/model_int8.onnx", f"{POTION}/tok_onnx.json")
    loc = MaxSimLocator(potion)
    toks = [len(loc.encode_kept(b)[0]) for b in bodies]
    n512 = sum(1 for x in toks if x == 512)
    print(f"chunk tokens max={max(toks)} n512={n512}", file=sys.stderr)
    if n512 and max(toks) > 512:
        print("FAIL: baked 512 cap", file=sys.stderr)
        return 1

    judge = Hs1(HS1, intra=a.intra)
    print(f"hs1 {judge.identity()}", file=sys.stderr)

    def tok_len(t):
        return len(judge.tok.encode(t).ids)

    qs = pools[: a.limit] if a.limit else pools
    records = []
    t_sel = {"pick": 0.0, "pack": 0.0, "static": 0.0}
    pairs = {"pick": 0, "pack": 0, "static": 0}

    for qi, p in enumerate(qs):
        if qi not in bank:
            continue
        union = p["union"]
        if not union:
            continue
        names = [os.path.basename(chunks[i]["path"]) for i in union]
        cand_bodies = [bodies[i] for i in union]
        rec = {"idx": qi, "stratum": p["stratum"], "query": p["query"],
               "targets": p["targets"], "names": names,
               "rel_in_union": p["rel_in_union"], "candidates": []}

        # ---- per candidate: windows, then three selections -----------------
        t = time.time()
        all_texts, owner = [], []
        for s, b in enumerate(cand_bodies):
            texts, _pr = plan_conditional(b, SPAN, loc)
            for k, tx in enumerate(texts):
                all_texts.append(tx)
                owner.append((s, k))
        db = build_index(all_texts)
        bm = bm25_scores(db, p["query"], len(all_texts), a.form)
        # potion mean-pool of every window, for the ensemble arm
        qv = potion.embed_ids(potion.encode(p["query"]))
        wvecs = potion.embed_batch_ids(potion.encode_batch(all_texts))
        wsim = wvecs @ qv
        t_sel["pick"] += time.time() - t

        # rank windows by BM25 (desc), unmatched (-inf) last but STABLE
        order_all = sorted(range(len(all_texts)),
                           key=lambda i: (-bm[i] if np.isfinite(bm[i]) else np.inf, i))

        picks = {"pick": [], "pack": [], "static": []}
        for s in range(len(cand_bodies)):
            mine = [i for i, (o, _) in enumerate(owner) if o == s]
            if len(mine) == 1:
                pick_txt = all_texts[mine[0]]
                picks["pick"].append({"text": pick_txt, "win": 0, "n": 1,
                                      "terms": [], "bm25": None})
                picks["pack"].append({"text": pick_txt, "win": 0, "n": 1})
                picks["static"].append({"text": pick_txt, "win": 0, "n": 1})
                continue
            # BM25 argmax among this candidate's windows
            best = min(mine, key=lambda i: (-bm[i] if np.isfinite(bm[i]) else np.inf, i))
            matched = [t for t in fts_tokens(p["query"])
                       if re.search(re.escape(t), all_texts[best], re.I)]
            picks["pick"].append({
                "text": all_texts[best], "win": owner[best][1], "n": len(mine),
                "terms": matched, "bm25": (None if not np.isfinite(bm[best])
                                           else float(bm[best])),
            })
            # pack: top windows by BM25, reassembled in original order
            ranked = sorted(mine, key=lambda i: (-bm[i] if np.isfinite(bm[i]) else np.inf, i))
            packed, chosen = pack(all_texts, ranked, PACK_TOKENS, tok_len)
            picks["pack"].append({"text": packed, "win": owner[best][1],
                                  "n": len(mine), "packed": len(chosen)})
            # ensemble: mean of (bm25 rank, potion rank) — ranks, not scores
            brank = {i: r for r, i in enumerate(ranked, 1)}
            prank = {i: r for r, i in enumerate(
                sorted(mine, key=lambda i: -wsim[i]), 1)}
            ens = min(mine, key=lambda i: (brank[i] + prank[i]) / 2)
            picks["static"].append({"text": all_texts[ens], "win": owner[ens][1],
                                    "n": len(mine)})

        for arm in ("pick", "pack", "static"):
            texts = [x["text"] for x in picks[arm]]
            t = time.time()
            sc = judge.score_pairs([(p["query"], tx) for tx in texts], f"{arm}/{qi}")
            pairs[arm] += len(texts)
            t_sel[arm] += time.time() - t
            order = sorted(range(len(sc)), key=lambda j: -sc[j])
            rank = next((pos for pos, j in enumerate(order, 1)
                         if names[j] in p["targets"]), None)
            rec[arm] = {
                "rank": rank,
                "logits": [float(v) for v in sc],
                "rel_logit": max((float(sc[s]) for s, i in enumerate(union)
                                  if i in set(p["rel_in_union"])), default=None),
                "picks": picks[arm],
            }
        records.append(rec)
        with open(a.out, "w") as f:
            json.dump({"artifact": judge.identity(), "span": SPAN,
                       "stride": SPAN // 2, "pack_tokens": PACK_TOKENS,
                       "query_form": a.form,
                       "word_floor": 40, "records": records,
                       "pairs": pairs, "timings_s": t_sel,
                       "max_pair_tokens": judge.max_pair_tokens}, f, indent=1)
        print(f"[{qi:2d}] pick={rec['pick']['rank']} pack={rec['pack']['rank']} "
              f"static={rec['static']['rank']} {p['query'][:40]!r}", file=sys.stderr)

    print(f"done {len(records)} q | pairs {pairs} | max_pair "
          f"{judge.max_pair_tokens}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
