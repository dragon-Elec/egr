#!/usr/bin/env python
"""Emit the fixed 28-pair rerank batch as plain text for the Rust probe.

The Rust probe must reproduce the shipped shape: ONE query x 28 candidate docs,
110-word slices, tokenized as cross-encoder pairs.  This script picks a probe
gate pool, pads its union to exactly 28 docs, and writes:

  line 0        the query
  lines 1..28   the 28 candidate doc texts (110-word slices)

so the Rust side tokenizes with the real hs1 tokenizer and never re-derives the
corpus.  Deterministic: pool 0 of the committed gate, first 3 padding indices.
"""
import json

PROBE = "/media/ray/data/maintainance/basic-RE/egr/bench/ettin-reranker/results/eval-gate"
OUT = "/media/ray/data/maintainance/basic-RE/egr/bench/hs-rerank-1/results/hs1_batch28.txt"
SLICE = 110
N = 28


def slice_words(body, n=SLICE):
    return " ".join(body.split()[:n])


def main():
    pools = json.load(open(f"{PROBE}/probe_pools.json"))
    chunks = json.load(open(f"{PROBE}/probe_chunks.json"))
    p = pools[0]
    union = list(p["union"])
    # pad to 28 with the first non-member chunk indices
    inunion = set(union)
    extra = [i for i in range(len(chunks)) if i not in inunion]
    while len(union) < N:
        union.append(extra.pop(0))
    union = union[:N]
    texts = [slice_words(chunks[i]["body"]) for i in union]
    with open(OUT, "w") as f:
        f.write(p["query"] + "\n")
        for t in texts:
            f.write(t.replace("\n", " ") + "\n")
    print(f"wrote {OUT}: 1 query + {len(texts)} docs (union {len(p['union'])} padded to {N})")
    print(f"query: {p['query']!r}")
    print(f"doc slice word counts: {[len(t.split()) for t in texts[:8]]}...")


if __name__ == "__main__":
    main()
