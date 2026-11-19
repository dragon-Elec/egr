# Pre-registration: CoREB doc-level gate for `--locator`

Written **before** the run. This decides whether the DEFAULT ever flips; it does
not affect the implementation, which ships default-OFF either way.

## Why this gate exists

The probe corpus cannot answer the question. It has **3 of 50 chunks over 110
words**, so `--locator` can act on ~6% of candidates and every measured margin
rests on 2 queries. CoREB is the test that has the population: **1744 code docs,
median 1280 chars, 24.7% over egr's 2000-char chunk cap** — i.e. docs that
actually chunk into several pieces.

## Data and labels

`bench/coreb/release_v2603/`, text2code split:
- `code_corpus` 1744 docs, `text2code_queries` 1123, `text2code_qrels` 5950 edges.
- qrels are `(query_id, doc_id, relevance)` with **rel=2 positive, rel=1
  same-problem hard negative**. There is **no passage/offset field** — check
  this in the report, it is the honest limitation of the source.

**Doc-group metric (the substitution, stated plainly).** A query is scored a hit
at rank k when the chunk at rank k belongs to a **rel=2 document**. This is
document-level grading applied to a chunk-ranked list. It is coarser than a true
passage label and it is the best the data supports; it is what makes the run
possible without new annotation.

## Sample

- **Queries:** the first 120 `language_constraint == "none"` queries in file
  order (deterministic, no sampling randomness). `none` because a
  language-constrained query adds a constraint egr cannot honour, which would
  measure the constraint rather than the locator.
- **Corpus:** the docs those queries' qrels touch, deduplicated, written to a
  temp tree as `<lang>/<doc_id>.<ext>`. Reference run: if that set is smaller
  than 300 docs the gate is too narrow and I say so.
- Both arms run over the SAME tree with the SAME queries, differing only in
  `--locator`.

## Pre-registered decision rule

**`--locator` moves the default only if BOTH hold:**

1. found@10 under `pick` (or `maxsim-rrf`) is **higher** than under `off`, and
2. the difference exceeds **Wilson 95% noise** for the two proportions at this n.

At n = 120 queries, the Wilson half-width on a proportion near 0.5 is roughly
±0.09 (≈ 11 queries). **A margin smaller than ~11 queries is noise and the
default STAYS OFF.** State the exact band computed from the observed counts.

A null is a published result. The default remains OFF unless the gate clears.

## What this gate does NOT claim

- It is one sample of 120 queries from one release; the probe corpus remains the
  only hand-labelled set.
- Doc-group hits reward finding any chunk of the right file, so an arm that
  scatters the right file's chunks upward scores well. Reported as a known
  leniency, with top-1 (strictest) alongside found@10.
- `maxsim-rrf` costs 1.36–2× judge pairs; a quality win there is only actionable
  if it clears the band AND the cost is acceptable — which the report states
  separately rather than folding into one verdict.
