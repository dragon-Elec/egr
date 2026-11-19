# Pre-registration: budget PACKING (the EviRerank step that was never fairly tested)

Written **before** any number in `REPORT_PACK.md` exists.

## Why this lane exists

`bench/window-locator-hs1/REPORT_BM25.md` shows the earlier BM25-pack arm was an
**invalid** test of packing: the registered AND-form FTS5 query matched nothing
on 11 of 11 multi-window candidates, so the "packed" text degenerated to window
0 — the head slice. **Packing with a working selector has never been measured.**

EviRerank (arXiv 2411.06254) beats both full-document reranking **and** MaxP at
matched budget precisely because of the packing step: blocks are selected, then
re-assembled **in original document order** into one compact context, and the
judge reads that. Its prefix arm also beats MaxP, which matches our own CoREB
finding (`off` 103 found / 64 top1 vs `pick` 102 / 53).

## The mechanism, fixed before measurement

1. **Grids.** 32-token windows stride 16 (the existing constant) and 64-token
   windows stride 32 (one new constant). Both grids get identical treatment, so
   a difference between them is window width and nothing else.
2. **Scoring.** Per-token MaxSim, `mean_i max_{j in window} cos(q_i, d_j)` over
   the potion table — the existing math, unchanged and already verified at
   cosine 1.000000000 against ORT.
3. **Selection.** Take windows in descending score until the **unique token
   budget** reaches ~600. "Unique" is load-bearing: overlapping windows count
   once, tracked as merged token-index ranges, **not** as a window count. A
   32-token window at stride 16 overlaps its neighbour by 16 tokens, so a
   window-count budget would pack roughly half the text the number implies.
4. **Packing.** Sort the selected windows by original position, **merge
   overlapping and adjacent ranges** into contiguous spans, then concatenate the
   spans **in original order** with the separator `"\n…\n"` (chosen because it
   is visually unambiguous in code and prose, and is one token in most
   tokenizers; the record stores the choice so it can be changed and re-measured
   rather than argued about).
   **Reconstruction is from the ORIGINAL CHUNK BYTES** via token→char spans,
   snapped outward to word boundaries — never by detokenizing. Detokenizing
   would produce text the source never contained, and the judge is reading
   source-shaped text on every other arm.
5. **Judge.** One hs1 draw per candidate on `(query, packed_text)`. A candidate
   that fits one window keeps the shipped 110-word slice exactly as today —
   the same rule the `pick` arms used, so short chunks are untouched by this
   change and the comparison isolates packing.

## Arms

| arm | selection |
|---|---|
| **P1 pack-free** | top-k by MaxSim score under the budget, no constraints |
| **P2 pack-head-anchored** | the FIRST window's range is always included, then top-k from the rest under the same budget |

P2 exists because the shipped path's strength is head awareness (`off` wins
top-1 on CoREB). P1 tests packing on its own merits; P2 tests whether packing
survives keeping that.

## Gate (pre-registered, no shopping afterwards)

A probe arm **passes** iff **all three** hold against the banked shipped
baseline (A = 36 top1 / 40 top3 / 45 found@10 / .8133 MRR at 21.3 pairs/q):

- `found@10 >= 46`,
- `top1 >= 36`,
- `MRR >= .8133`.

That is "beat shipped on recall with zero top-1 loss". **If both arms fail on
both grids, this is a null: report it and stop.** No third arm, no budget sweep,
no separator variants after seeing numbers.

## Stage 2 — CoREB, only if a probe arm passes

`coreb_gate.py` protocol unchanged: n=120, same query sample, doc-group metric,
`off` banked at 103 found / 64 top1. The passing arm must clear the **Wilson
95 % band** against `off`; otherwise the default stays OFF and the result is
documented. A probe pass with a CoREB null is a real outcome and is reported as
one.

## Stage 3 — Rust, only if CoREB clears

`--locator pack` added to the existing enum, packing as a new function in
`src/quick/locator.rs`, default OFF, `document_digest` untouched,
`timings_ms.locator` + `judge_pairs` telemetry, CLI.md with measured numbers,
35,840 B caps. **If CoREB does not clear, no Rust wiring at all** — the verdict
lives in bench.

## Budget accounting that must be reported

For the printed example and for every arm: candidate token count, number of
windows scored, number selected, unique tokens kept, final packed token count,
span count, whether the head was included, and `max_pair_tokens`. The packed
text is printed once, end to end, **before** any sweep runs and inspected by eye
— a "successful" run that packed garbage would otherwise look like a result.

`max_pair_tokens` must stay under 2048; the potion tokenizer must be
`no_truncation`/`no_padding` (the 512 trap that has bitten this repo twice).

## Known risk, stated now

On the probe corpus the median chunk is 82 tokens and the max is 978. A 600-token
budget therefore **compresses nothing** for most chunks — it packs the whole
chunk. The honest comparison is thus "600 tokens of selected content" vs
"the shipped 110-word head slice" (~150 tokens), not "600 vs the whole chunk".
If that is what the numbers show, the report says so rather than describing it
as budget compression.
