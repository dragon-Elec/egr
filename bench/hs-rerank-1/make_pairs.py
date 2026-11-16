#!/usr/bin/env python
"""Emit 3 fixed tokenized pairs from the probe corpus for split verification.

Uses the real hs1 tokenizer and three real (query, 110-word slice) pairs from
the committed probe gate so the verification runs the deployment shape, not
toy ids.  Writes pairs.json = [[ids, mask], ...] ready for split_external.py.
"""
import json

from tokenizers import Tokenizer

PROBE = "/media/ray/data/maintainance/basic-RE/egr/bench/ettin-reranker/results/eval-gate"
TOK = "/tmp/opencode/hsrank-probe/tokenizer.json"


def slice_words(body, n=110):
    return " ".join(body.split()[:n])


def main():
    pools = json.load(open(f"{PROBE}/probe_pools.json"))
    chunks = json.load(open(f"{PROBE}/probe_chunks.json"))
    tok = Tokenizer.from_file(TOK)
    pairs = []
    for p in pools[:3]:
        union = p["union"]
        doc = slice_words(chunks[union[0]]["body"])
        enc = tok.encode(p["query"], doc)
        pairs.append([enc.ids, enc.attention_mask])
        print(f"pair: q={p['query'][:50]!r} len={len(enc.ids)}")
    json.dump(pairs, open(f"{PROBE}/hs1_pairs.json", "w"))
    print(f"wrote {PROBE}/hs1_pairs.json ({len(pairs)} pairs)")


if __name__ == "__main__":
    main()
