# REPORT — T3: the 56-79 chunk band

2026-11-24. Task text: `docs/DISPATCH.md` §3 T3. Acceptance: a table and a
yes/no on whether 80 is the right boundary.

**Answer: the band is now measured, and it does NOT favour the deep route —
depth 25/28 and depth 40/40 are tied on found@10 at 67 chunks (41/50 each),
while 40/40 is worse on top1 (32 vs 33) and MRR (0.6997 vs 0.7123). The shipped
threshold of 80 is not contradicted by this measurement, and it is now the
measured-conservative choice rather than a reasoned one for the 56-79 band.**

## 1. What changed

Nothing in `src/`. This task is a measurement plus its fixture:

| path | what |
|---|---|
| `bench/chunk-band-56-79/gen.py` | the first fixture attempt (60 synthetic runbooks) — committed because its rank distribution is a finding (see §4), not because the measurement uses it. |
| `bench/chunk-band-56-79/probe75/` | **the fixture actually used**: `probe/corpus` copied and padded with 25 unrelated-but-plausible files, 67 chunks. The original tree is untouched. |
| `bench/chunk-band-56-79/probe75_run.py` | the scorer: same corpus, same queries, shallow vs deep, found@10 / top1 / MRR, with the 26-40 static subset reported separately. |
| `bench/chunk-band-56-79/*.json` | the three result artifacts cited below. |

## 2. The table

`egr quick <q> <corpus> --k 10`, hs1 judge via a warm daemon, 50 probe queries.
`shallow` = what the shipped route sends on a 56-79 chunk tree (25 / 28).
`deep` = the configuration the route selects at ≥ 80 chunks (40 / 40), forced
with `--static-depth 40 --union-cap 40` so only the pool changes.

| corpus | chunks | arm | found@10 | top1 | MRR |
|---|---|---|---|---|---|
| `probe/corpus` (baseline re-run) | 42 | shallow 25/28 | 44/50 | 35 | 0.7570 |
| | | deep 40/40 | 44/50 | 35 | 0.7567 |
| `probe75/` (**the band**) | 67 | shallow 25/28 | **41/50** | **33** | **0.7123** |
| | | deep 40/40 | 41/50 | 32 | 0.6997 |
| `probe75/` | 67 | deep 60/60 | 41/50 | 33 | 0.7189 |

Reading it:

- **Corpus size costs recall, depth does not recover it.** Padding each answer
  with 25 unrelated-but-plausible chunks takes found@10 from 44 to 41 in BOTH
  arms; no depth setting puts those three answers back. That is a candidate-
  selection ceiling (they are not in the pool for the shallow arm and are placed
  below 10 by the rerank for every arm), not a depth problem.
- **Deeper is not better in the band.** 40/40 loses a top1 and 0.0126 MRR to
  25/28 on the same 67 chunks; 60/60 recovers the top1 and edges MRR, which says
  the differences at this size are ordering noise, not a trend in depth.
- **Only 3 of 50 answers sit at static rank 26-40** — the population the depth
  difference can affect — and neither arm finds any of them at 10, so the band's
  own subset cannot separate the arms either way.
- Two queries have their answer at static rank > 40: shallow finds 1, deep finds
  0. Adding candidates displaced it out of the top 10 — the same mechanism that
  measured depth 40 as harmful on the 50-chunk probe (44/48 vs 45/48), and it
  is visible here as a single query.

**Yes/no on 80:** nothing in 56-79 argues for lowering it. The evidence is now
50 chunks (deep tied-to-harmful), 67 chunks (deep tied on found@10, worse on
ordering), ~900 chunks (CoREB, deep +9 found@10). The crossover is somewhere
between 67 and ~900 and remains unmeasured; 80 is a conservative point inside
that unmeasured interval, not a validated optimum. If someone wants to move it,
the number to beat at 67 chunks is 41/50 with 33 top1, and no depth in
{25, 40, 60} beat that.

## 3. Why the fixture is the probe, padded

`probe/corpus` is the banked 50-query fixture and must not move, so it is copied
and padded: that changes ONE variable (corpus size) and leaves the queries and
their answers exactly as banked. The census is asserted by the scorer
(`census: 67 chunks over 67 files`), not assumed — the first attempt printed
`25` because `--fast` returns the routed depth, and `28` because the union cap
clipped it; the census call now passes `--static-depth 200 --union-cap 200`.

Baseline discipline: the same harness on the unmodified tree reproduces the
known shape (44/50 found@10, both arms equal). It does not reproduce the banked
"45/48" digit for digit because that count is over answerable queries at a
different k; that difference is a counting difference, and the ranking shape —
deep no better than shallow — is identical.

## 4. The fixture that failed, and why it is kept

The dispatch asked for "a ~60-chunk tree whose answers sit at static ranks
20-40". Two attempts, both measured:

1. **Topical notes** (60 files, one fact each, queries paraphrasing the fact):
   **41 of 49 answers at static rank 1**, 3 at 2, 2 at 3, 2 at 6, 1 at 9 — the
   corpus cannot exercise the band at all, because potion ranks a paraphrase of
   a note at the top no matter how the query is worded.
2. **Near-duplicate runbooks** (60 chunks from one template across 10 symptoms ×
   10 checks, 80 queries): all 76 answers at ranks **1-6**. Every chunk shares
   the template's vocabulary, and the static leg still separates them on the
   detail that distinguishes them.

Both are in `gen.py` with their distributions in this report. The conclusion is a
fixture-design finding worth keeping: **on a 60-chunk corpus, a realistic answer
is at static rank 1-6, and an answer at rank 26-40 requires ~25 chunks that are
MORE similar to the query than the answer is — i.e. a corpus built as decoys for
that one query.** Such a corpus measures its decoys, not the band.

## 5. Suite

Not run: no `src/` file changed in this task, so the suite state is the one
recorded in `docs/REPORT-T1.md` (263 / 0 / 3 + 34, 0 warnings) at `5a13f98`.

## 6. What I could not do

- **Measure the crossover between 67 and ~900 chunks.** Options are CoREB (in
  `bench/static-compare/data`, ~900) and the repo's own larger trees (not a
  search fixture). A ladder of real corpora at 67 / 150 / 300 / 900 with the same
  queries would settle 80; it needs a corpus source, not a harness.
- **Make the 56-79 band show a depth effect at all.** §4 is the evidence that a
  synthetic 60-chunk corpus cannot, and §2 that the real one has only 3 candidates
  in the affected rank window.
