# Pre-registration — query-agnostic content-aware slice

**Written and committed BEFORE any inference.** Any arm not named here is
post-hoc and must be labelled as such.

## The hypothesis

`slice_words(body, 110)` keeps the FIRST 110 words. It wins every measured
comparison because a chunk cut at a line boundary opens with what says what
the unit IS (imports, signature, docstring) — that identity context is why
pick32 / MaxSim-pack / whole-file all lost.

Its failure is different and narrower: the answer is sometimes LATER than
word 110 and is then unreachable. `idx40` is the canonical case — the literal
`USB disconnect` line sits at word 162, and hs1 scores a window containing it
at −9.04 while scoring the head slice's boot-noise filler at −8.07. The judge
can recognise the answer; the slice never shows it to the judge.

So: keep the opener, spend the rest of the budget on content that carries
signal. Query-agnostic by construction — a property of the CHUNK, computed
once and cacheable by the blake3 of its text — therefore 0 ms at query time,
unlike every selector family that failed.

## Measured BEFORE the run (this is the honest ceiling)

From `pools.json`, the committed 50-query / 1,071-candidate frame:

| fact | value |
|---|---|
| candidates scored | 1,071 |
| candidates > 110 words | **92 (8.6%)** |
| chunk word counts | min 3, median 36, p90 98, max 262 |
| chunks > 110 words | 3 of 50 |

**Any slice change can only affect 92 of 1,071 candidate scores.** The other
979 receive byte-identical text under every arm below. This is stated up front
because it bounds the outcome: a large gain is arithmetically implausible, and
a null is the expected result. The value of this run is to close the cell with
a number, not to find a win.

## Arms — all 110 words total, so pair count and cost are identical

| arm | text |
|---|---|
| **A** | first 110 words (SHIPPED — reused from `arms.json`, never re-run) |
| **S1 head60+dense50** | first 60 words, then the highest-signal 50 words taken from later lines |
| **S2 head60+tail50** | first 60 words, then the last 50 words |
| **S3 spread** | first 40 words, then 70 words sampled at even stride across the remainder |

Line signal for S1, deterministic and model-free: a line's score is
`distinct_nonstopword_tokens / sqrt(token_count)`, ties broken by earlier line.
Non-stopword = not in a 60-word English function-word list, not pure
punctuation. This favours identifier-dense and literal-bearing lines and
punishes repetitive filler, which is exactly the idx40 failure shape.

`words == 0` (whole chunk) and `body <= 110 words` are untouched by all arms.

## Gates — pre-registered, pass/fail

- **C1 RECALL**: `found@10 >= 46` on the probe (shipped A = 45). Strictly
  greater, because a tie is not a gain.
- **C2 TOP1**: `top1 >= 36` (shipped A = 36). No top-1 loss permitted.
- **C3 COST**: pair count identical to A (1,071) and wall time `<= 1.15x` A.
  Any arm that fails C3 is not deployable regardless of C1/C2.
- **C4 CACHE**: the slice must be computable from chunk text alone (no query,
  no model). Verified by construction: the function signature takes only
  `(body, budget)`.

**A null closes the cell.** If no arm reaches C1, the head slice stays and the
content-aware slice is recorded as measured-dead beside pick32, packing,
whole-file and BM25 selection. Do not re-open without a new pre-registration.

## Forbidden moves (named before the run so they cannot be invented after)

1. No width sweep. 110 words is the shipped unit; the width axis is closed
   (`REPORT_WHOLEFILE.md`, `slice_width.py`).
2. No third or fourth arm added after seeing S1/S2.
3. No query-dependent signal. Adding the query makes it a selector, and every
   selector family measured on this frame lost.
4. No per-candidate budget. Equal-N per candidate is the whole reason the
   variable-N bias (`corr(score,N) = +0.298`) cannot return.
5. No tuning the stopword list to the probe's answers.

## Falsifier

If S1/S2/S3 land within ±1 of A on both found@10 and top1, the conclusion is
that the probe has too few long chunks for the question to be answerable here —
NOT that the idea is refuted — and the honest next step is CoREB (24.7%
multi-chunk), not a re-tune. That distinction is stated now so a null is not
later re-read as a win or a refutation.
