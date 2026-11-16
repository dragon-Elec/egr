#!/usr/bin/env python
"""Build the fixed 20-text numerics battery + the sanity case.

Deterministic, derived only from committed artifacts (probe_chunks.json), so a
re-run reproduces the same strings. Buckets per the dispatch:
  10 short  (~30 tok), 5 mid (~700 tok), 5 long (>2000 tok; 2 of them exceed
  MAX_TOK=2048 on purpose so the truncation path is compared too).

Usage: make_texts.py   ->  texts.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = "/media/ray/data/maintainance/basic-RE/egr"
GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"

from tokenizers import Tokenizer  # noqa: E402

tok = Tokenizer.from_file(f"{EGR}/models/bekko-a25m/tokenizer.json")


def ntok(s):
    return len(tok.encode(s, add_special_tokens=True).ids)


def slice_tokens(stream, start, want_tokens):
    """Char-slice `stream` from `start` until it holds ~want_tokens tokens.

    Char length is a proxy for tokens (~4.3 chars/tok measured on this corpus),
    so binary-search the char end rather than trusting a constant: a wrong
    constant is what produced a 1153-token "~700" bucket on the first pass.
    """
    lo, hi = start + 200, min(len(stream), start + want_tokens * 12)
    if hi <= lo:
        raise SystemExit(f"stream too short at {start}: need {want_tokens} tok")
    for _ in range(12):
        mid = (lo + hi) // 2
        if ntok(stream[start:mid]) < want_tokens:
            lo = mid
        else:
            hi = mid
    return stream[start:hi]


def main():
    chunks = json.load(open(f"{GATE}/probe_chunks.json"))
    bodies = [" ".join(c["body"].split()) for c in chunks]
    bodies.sort(key=lambda b: -len(b))
    joined = " ".join(bodies)          # one long deterministic stream
    if ntok(joined) < 12000:
        # 50 probe chunks are ~7.5k tok; tile so the long bucket has room
        joined = " ".join([joined] * 4)
    total_tok = ntok(joined)
    print(f"stream: {len(joined)} chars, {total_tok} tokens")

    out = {"short": [], "mid": [], "long": []}
    # 10 short: ~50-110 tokens each from 10 distinct files (content spread)
    for i, b in enumerate(bodies[:10]):
        out["short"].append(b[:160])

    # 5 mid ~700 tokens, non-overlapping windows into the stream
    for i in range(5):
        out["mid"].append(slice_tokens(joined, 100 + i * 4200, 700))

    # 5 long 2100-2800 tokens; the last two exceed MAX_TOK=2048 on purpose
    for i, want in enumerate((2100, 2250, 2400, 2600, 2800)):
        out["long"].append(slice_tokens(joined, 23000 + i * 16000, want))

    texts = out["short"] + out["mid"] + out["long"]
    labels = ([f"short{i}" for i in range(10)] + [f"mid{i}" for i in range(5)]
              + [f"long{i}" for i in range(5)])
    recs = [{"label": l, "bucket": l.rstrip("0123456789"), "text": t,
             "ntok_raw": ntok(t), "ntok_used": min(ntok(t), 2048)}
            for l, t in zip(labels, texts)]

    sanity = {
        "query": "how to rotate aws credentials",
        "docs": [
            "def rotate_keys(profile): refresh the access token via sts and update ~/.aws/credentials",
            "The chef seasoned the roux until it turned a golden brown color",
            "aws_credentials_rotate.py: lambda handler that expires old keys after creating new ones",
        ],
    }
    json.dump({"texts": recs, "sanity": sanity}, open(f"{HERE}/texts.json", "w"), indent=1)
    for r in recs:
        print(f"{r['label']:8s} raw={r['ntok_raw']:5d} used={r['ntok_used']:5d}")
    print(f"wrote {HERE}/texts.json  ({len(recs)} texts)")


if __name__ == "__main__":
    main()
