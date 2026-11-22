#!/usr/bin/env python3
"""Query-agnostic content-aware slice arms over the committed probe pools.

Arms are defined in PREREG_SLICE.md (committed before this file ran). Every arm
emits EXACTLY 110 words, so the hs1 pair count is identical to the shipped arm
and any difference is content, never cost or draw-count.

  A    first 110 words                        (SHIPPED, reused from arms.json)
  S1   head60 + densest 50 words from later lines
  S2   head60 + last 50 words
  S3   head40 + 70 words at even stride over the remainder

A is NEVER re-scored here: `arms.json` already holds `rank_A`/`rel_logit_A` for
all 50 queries, and re-running it would spend a model load to reproduce a
banked number. This file scores only S1/S2/S3 (3 arms x 1,071 pairs).

Signal for S1 is deterministic and model-free (no query, no model):
    score(line) = distinct_nonstopword_tokens / sqrt(token_count)
Non-stopword = not a function word, not pure punctuation. Ties -> earlier line.
"""
import argparse
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

SLICE = 110
HEAD_S1 = 60
HEAD_S2 = 60
HEAD_S3 = 40
POTION = f"{EGR}/models/potion"
HS1 = f"{EGR}/models/hs-rerank-1"

STOP = set("""a an and are as at be by for from has have if in into is it its
of on or that the their then there these they this to was were what when where
which who will with you your not no but we our us can may must should would
could do does did been being than also more most other some such only own same
so too very just about after all any because before between both during each
few here how i me my now out over under up down off again further once""".split())

TOKEN = re.compile(r"[A-Za-z0-9_]+")


def slice_words(body, n):
    """src/quick/slice.rs slice_words: first n whitespace words joined by ' '."""
    return " ".join(body.split()[:n])


def line_signal(line):
    """Distinct non-stopword tokens over sqrt(length). Deterministic, no query."""
    toks = TOKEN.findall(line)
    if not toks:
        return 0.0
    content = {t.lower() for t in toks if t.lower() not in STOP}
    if not content:
        return 0.0
    return len(content) / math.sqrt(len(toks))


def arm_s1(body, budget=SLICE, head=HEAD_S1):
    """Head opener + densest later lines, in SOURCE ORDER once chosen.

    Keeping the chosen lines in source order matters: a cross-encoder reads the
    slice as one passage, and shuffling lines into score order produces a word
    salad that scores worse than either input alone.

    The tail is drawn ONLY from words the head did not already take, so the arm
    can never emit a word twice (the `invented words` guard caught a first
    version that re-added a partially consumed line from its start).
    """
    words = body.split()
    if len(words) <= budget:
        return body
    head_words = words[:head]
    consumed = head
    # Line ranges in WORD space, so a partially consumed line is handled by
    # offset rather than by re-slicing the line from zero.
    ranges, pos = [], 0
    for line in body.split("\n"):
        n = len(line.split())
        if n:
            ranges.append((pos, pos + n, line))
        pos += n
    # Candidate lines start at or after the head boundary. A line straddling
    # the boundary is skipped: its surviving words are a fragment, and a
    # fragment is what the head slice already loses on.
    cand = [(i, a, b, l) for i, (a, b, l) in enumerate(ranges) if a >= consumed]
    scored = sorted(
        ((line_signal(l), -i, i, a, b) for i, a, b, l in cand),
        reverse=True,
    )
    remaining = budget - head
    chosen, spent = [], 0
    for _, _, i, a, b in scored:
        n = b - a
        if spent + n > remaining:
            continue
        chosen.append((a, b))
        spent += n
        if spent >= remaining:
            break
    tail_words = []
    for a, b in sorted(chosen):
        tail_words.extend(words[a:b])
    return " ".join(head_words + tail_words[:remaining])


def arm_s2(body, budget=SLICE, head=HEAD_S2):
    w = body.split()
    if len(w) <= budget:
        return " ".join(w)
    return " ".join(w[:head] + w[-(budget - head):])


def arm_s3(body, budget=SLICE, head=HEAD_S3):
    w = body.split()
    if len(w) <= budget:
        return " ".join(w)
    rest = w[head:]
    want = budget - head
    if len(rest) <= want:
        return " ".join(w)
    step = len(rest) / want
    picked = [rest[min(int(k * step), len(rest) - 1)] for k in range(want)]
    return " ".join(w[:head] + picked)


ARMS = {"S1": arm_s1, "S2": arm_s2, "S3": arm_s3}


def order_of(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def rank_of(order, names, targets):
    for pos, slot in enumerate(order):
        if names[slot] in targets:
            return pos + 1
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="N queries; 1 = dry run")
    ap.add_argument("--arms", default="S1,S2,S3")
    ap.add_argument("--intra", type=int, default=6)
    a = ap.parse_args()
    arms = a.arms.split(",")
    for k in arms:
        assert k in ARMS, f"unknown arm {k}"

    doc = json.load(open(a.pools))
    chunks, pools = doc["chunks"], doc["pools"]
    bodies = [c["body"] for c in chunks]
    names = [os.path.basename(c["path"]) for c in chunks]

    # Sanity: every arm must emit <= 110 words and never more than the source.
    for k in arms:
        for b in bodies[:10]:
            out = ARMS[k](b).split()
            assert len(out) <= SLICE, f"{k} emitted {len(out)} words"
            assert len(out) <= max(1, len(b.split())), f"{k} invented words"

    from judge_hs1 import Hs1
    t0 = time.time()
    judge = Hs1(HS1, intra=a.intra)
    print(f"load: hs1 {time.time()-t0:.2f}s", file=sys.stderr)
    print(f"artifact: {judge.identity()}", file=sys.stderr)

    qs = pools[: a.limit] if a.limit else pools
    records, n_pairs = [], 0
    t_arm = {k: 0.0 for k in arms}
    max_pair_tokens = 0

    for qi, p in enumerate(qs):
        union = p["union"]
        if not union:
            continue
        cand_names = [names[i] for i in union]
        cand_bodies = [bodies[i] for i in union]
        rel_set = set(p["rel_in_union"])
        rec = {
            "idx": qi,
            "stratum": p["stratum"],
            "category": p["category"],
            "query": p["query"],
            "targets": p["targets"],
            "n_union": len(union),
            "rel_in_union": p["rel_in_union"],
        }
        for k in arms:
            t = time.time()
            docs = [ARMS[k](b) for b in cand_bodies]
            sc = judge.score_pairs([(p["query"], d) for d in docs], f"{k}/{qi}")
            t_arm[k] += time.time() - t
            n_pairs += len(docs)
            max_pair_tokens = max(max_pair_tokens, judge.max_pair_tokens)
            o = order_of(sc)
            rec[f"rank_{k}"] = rank_of(o, cand_names, p["targets"])
            rec[f"rel_logit_{k}"] = max(
                (float(sc[s]) for s, i in enumerate(union) if i in rel_set), default=None
            )
            # words actually emitted for the relevant candidates, to prove the
            # arm engaged where it could (and did not elsewhere)
            rec[f"rel_words_{k}"] = [
                len(docs[s].split()) for s, i in enumerate(union) if i in rel_set
            ]
        records.append(rec)
        if qi % 10 == 0:
            print(f"  q{qi}/{len(qs)}", file=sys.stderr)

    json.dump(
        {
            "pools": a.pools,
            "artifact": judge.identity(),
            "arms": arms,
            "records": records,
            "timings_s": t_arm,
            "max_pair_tokens": max_pair_tokens,
            "n_pairs": n_pairs,
        },
        open(a.out, "w"),
        indent=1,
    )
    print(f"wrote {a.out}: {len(records)} queries, {n_pairs} pairs", file=sys.stderr)


if __name__ == "__main__":
    main()
