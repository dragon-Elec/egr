# Fixing the window-score length bias: the statistic that works is the one that never sees N

**VERDICT IN ONE PARAGRAPH — the design I would ship: `pick32`, the MaxSim
locator choosing ONE 32-token window per candidate.** It is the only arm that
passes the pre-registered criterion 1: `found@10 47/48`, `top3 41/48`,
`top1 35/48`, `MRR .8093`, and **`corr(score, N) = 0.000` because the candidate
score is one logit from one window — the statistic never sees N, so there is
nothing to debias.** It costs **25 pairs/query, exactly the shipped cost**
(1.00×), because one window per candidate is what today's slice already pays.
The two other corrections do NOT work: z-scoring by N bucket kills the
correlation (+0.006) but also kills recall (44/48 found, 34/48 top3), and
top-k mean keeps recall (47/48) while leaving the correlation at +0.28 — a
correction that keeps recall but not independence has fixed nothing, as the
brief said it would. A *plain* full-window-max arm reaches the same 47/48 but
costs **7.4×** and keeps the correlation.

## Provenance

| | |
|---|---|
| new code | `bias_correct.py` (three corrections), `run_bias_arms.py` (window bank), `score_bias_arms.py`, `score_bias_arms2.py` (arm scoring) |
| data | `bias_bank.json` — every window's hs1 logit at 32 and 64 tokens for every candidate, plus the locator's choice. **One inference pass, then all statistics offline.** |
| reused | `judge_hs1.py`, `locator_maxsim.py`, `potion_static.py`, `slice_width.py`, `pools.json` |
| reference | `arms.json` arm A (S110), loaded not re-run |
| hs1 | `hs-rerank-1:fa59a8798e868226:609d8f4c067cd395` |
| inference | 15 317 pairs, max pair **178** tokens of 8192, `n_tokens==512 == 0`, max chunk 978 tokens |
| runtime | Python ORT 1.27 + numpy potion. **REPLICA NUMBERS.** |
| git | harness at `84597eb` + these files. **No `src/` change.** |

## Job 1 — the three corrections, scored

Each correction turns a candidate's list of window logits into ONE comparable
score. Metrics on the 48 scored queries; `corr(score,N)` is over all 1021
candidates and is the number that decides whether the bias was actually fixed.

| correction | top1 | top3 | found@10 | MRR | corr(score,N) pearson | spearman |
|---|---:|---:|---:|---:|---:|---:|
| plain `max` (the biased baseline) | 35/48 | 43/48 | **47/48** | .8207 | **+0.298** | +0.366 |
| **1. `bucket`** (z-score within N bucket) | 33/48 | **34/48** | **44/48** | .7393 | **+0.006** | +0.004 |
| **2. `topk`** (mean of 3 best) | 36/48 | 41/48 | **47/48** | .8231 | **+0.284** | +0.305 |
| **3. `distinct`** (max − median window) | 25/48 | 34/48 | 43/48 | .6426 | **+0.614** | +0.775 |

**Bucket boundaries actually used** (built from the measured N distribution,
merged so every bucket holds ≥ 40 candidates; `MIN_BUCKET = 40`):

| N bucket | n | mean | std |
|---|---:|---:|---:|
| 1 | 579 | −8.259 | 2.390 |
| 2–4 | 90 | −8.607 | 2.775 |
| 5–8 | 98 | −7.059 | 2.264 |
| 9–16 | 83 | −6.100 | 3.572 |
| 17–36 | 92 | −5.377 | 3.184 |
| 37+ | 79 | −6.153 | 3.108 |

At 64 tokens the buckets shift (N 1 / 2–2 / 3–4 / 5–8 / 9–16 / 17–36) and the
conclusions do not change: `bucket64` corr +0.000 with 43/48 found.

**Verdicts on Job 1:**

- **`bucket` fixes the statistic and breaks the product.** ρ = +0.006 is
  essentially perfect independence, and it costs 3 found@10 and **9 top3**.
  The reason is visible in the table above: z-scoring throws away absolute
  relevance, so a chunk scoring −2.0 among uniformly bad chunks outranks one
  scoring −9.0 among worse ones. Equalising buckets is not the same as
  preserving comparability, and this is the cost of confusing the two.
- **`topk` is the honest near-miss.** It recovers top1 to 36 and keeps 47/48
  found — as good as `max` on recall, better on top1 — but ρ stays at +0.284.
  **A correction that keeps recall without killing the correlation has fixed
  nothing**, exactly as the brief warned. Reported as a fail.
- **`distinct` is the worst of both.** ρ = +0.614 (worse than plain max,
  because stand-out-ness grows with the spread, which grows with N) and 43/48.
- **The floor variants do not rescue `bucket`.** Applying the correction only
  to windowed chunks and leaving N=1 candidates on their slice score gives
  `floor-bucket32` 43/48 with ρ = +0.565 — i.e. *worse* correlation than plain
  max, because now the N=1 candidates are systematically scored on a different
  scale than everyone else. That is the failure mode this variant was meant to
  prevent; it is recorded as another fail.

## Job 2 — width × picker × correction

The key structural fact this lane establishes: **a picker scores one window per
candidate, so `corr(score,N) ≡ 0` by construction.** The bias is not corrected,
it is *unrepresentable* — there is no N in the statistic. And it costs the
shipped number of pairs.

| arm | top1 | top3 | found@10 | MRR | pairs/q | × ship | corr(score,N) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A (S110, shipped)** | **36/48** | 40/48 | 45/48 | .8133 | 25 | 1.00 | — |
| max32 (all windows) | 35/48 | 43/48 | 47/48 | .8207 | 184 | **7.38** | +0.298 |
| bucket32 | 33/48 | 34/48 | 44/48 | .7393 | 184 | 7.38 | +0.006 |
| topk32 | 36/48 | 41/48 | 47/48 | .8231 | 184 | 7.38 | +0.284 |
| floor-bucket32 | 29/48 | 34/48 | 43/48 | .6991 | 184 | 7.38 | +0.565 |
| floor-topk32 | 36/48 | 41/48 | 47/48 | .8231 | 184 | 7.38 | +0.284 |
| **pick32 (MaxSim, 1 window)** | **35/48** | **41/48** | **47/48** | **.8093** | **25** | **1.00** | **+0.000** |
| max64 | 35/48 | 41/48 | 47/48 | .8072 | 96 | 3.84 | +0.261 |
| bucket64 | 33/48 | 34/48 | 43/48 | .7319 | 96 | 3.84 | +0.000 |
| topk64 | 36/48 | 43/48 | 47/48 | .8256 | 96 | 3.84 | +0.227 |
| floor-topk64 | 36/48 | 43/48 | 47/48 | .8256 | 96 | 3.84 | +0.227 |
| **pick64 (MaxSim, 1 window)** | 34/48 | 40/48 | 46/48 | .7880 | **25** | **1.00** | **+0.000** |

**The bias does not migrate into the locator.** Checking the potion MaxSim
choice score itself against N: **corr = +0.047 at 32 tok and +0.018 at 64 tok**
(442 / 408 windowed candidates). A weak static model picking its best window is
not the same statistic as a cross-encoder's max over N windows, empirically.

**Per-query behaviour of `pick32`** (the shipped candidate):
- recovers **idx 17** (14 → 7) and **idx 40** (15 → 2), loses no recall at all
- loses top1 on **idx 6** (1 → 4) and **idx 14** (1 → 3), gains one on **idx 5**
- **idx 13** stays exactly at rank 1: it is floor-protected (5 words,
  1 window), so its logit is untouched at −4.3520 — and unlike the plain
  `max32` arm, **no long chunk can leapfrog it**, because nobody gets extra
  draws.

## The three diagnostic queries

| idx | phenomenon | A | max32 | pick32 | pick64 |
|---|---|---:|---:|---:|---:|
| **13** | floor-protected; must NOT move | **1** | **2** (bias) | **1** | **1** |
| **40** | answer at word 162 of 167; needs windows | 15 | 2 | **2** | 8 |
| **42** | was destroyed by mean-pool picking | **6** | 2 | 4 | **1** |

idx 13 is the clean proof: under plain `max` a 46-window log chunk overtakes a
5-word chunk whose score never changed; under `pick32` it cannot, because that
log chunk contributes one logit like everyone else.

## Job 3 — is a real multi-chunk testbed reachable without new annotation?

**CoREB can give document-level labels, not chunk-level ones — but the corpus
is structured such that document-level is enough to build a chunk test.**

- `code_corpus` (1744 docs): median **1280 chars / 163 words**, max 5346 chars.
  **24.7 % exceed egr's 2000-char chunk cap** and 1171 docs (67 %) exceed 110
  words, so this corpus actually exercises chunking — unlike probe/corpus where
  3 of 50 chunks are long.
- `text_corpus` (875 docs): median **2072 chars**, 470 docs over 2000 chars.
- **The qrels are `(query_id, doc_id, relevance)` with rel=2 positive and rel=1
  same-problem hard negative, and there is NO offset/line/passage field**
  (checked the schema). So CoREB cannot say *which chunk* of a document answers
  a query.
- **But it does not need to.** A multi-chunk test only needs "the answering
  chunk is inside this document". Treat each document's chunks as a group: a
  query is scored a hit when the top-ranked chunk belongs to a rel=2 document.
  That is an unambiguous, annotation-free chunk-level metric — coarser than a
  true passage label, and it is the honest thing to say about it.
- **Cost: small.** A driver that writes 1744 code docs to a temp tree and runs
  `egr quick --json` per query is a few hundred lines of the same harness shape
  already committed here. No labels to build. **Not run this lane** per the
  brief.

**Recommendation:** the corpus question is answerable and cheap, and it is the
one thing that would make the +1/+2 differences measured here meaningful rather
than noise. **The next lane should be CoREB with document-group hits**, not
another probe-corpus arm.

## Pre-registered verdicts

| # | criterion | verdict |
|---|---|---|
| **1** | found@10 ≥ 46 AND top3 ≥ 41 AND \|corr(score,N)\| < 0.15 | **PASSES for `pick32` only** (47 / 41 / 0.000) |
| **2** | a corrected arm meeting 1 at ≤ 1.5× shipped pairs is shippable | **`pick32` is shippable — 1.00× (25 pairs/query, the shipped count)** |
| **3** | if nothing passes, say which of (a) fixed per-query budget or (b) 110 forever | not needed — but noted below |

All other arms fail criterion 1 on one leg or another; the table above marks
each. The full-grid form is in `score_bias.txt`.

## What I would ship, and its residual risks

**`pick32`: MaxSim (potion, per-token) selects one 32-token window per
candidate; hs1 scores that one window; rank by logit.** Same pair count as
today, `corr(score,N) = 0` by construction, +2 found@10 and +1 top3 over the
shipped slice, −1 top1.

Risks I am not hiding:

1. **The gain is 2 queries** (idx 17, idx 40). n=48. Wilson intervals on 47/48
   vs 45/48 overlap almost entirely. This is a direction, not a result.
2. **`pick32` is −1 top1 and −0.004 MRR versus the shipped slice**, so it is not
   a clean win on every metric. idx 6 and idx 14 each lose rank 1.
3. **It depends on a static locator that agrees with hs1 on argmax only 6 of 27
   times** (measured in `REPORT_MAXSIM.md`/`corr.txt`). The design works because
   one window is scored, not because the picker is good. A better picker is
   upside, not a prerequisite — but a *pathological* picker would show up as
   recall loss the way `B110-mean` did, so any implementation should keep the
   fallback: if the locator's chosen window scores below the 110-word slice, the
   slice is the safer answer.
4. **`pick64` is strictly worse** (46/48, MRR .7880) and must not be shipped;
   width 32 is doing real work here.
5. **Replica numbers**, and the same 3-long-chunks corpus limitation as every
   report in this directory — which is why item 3 of Job 3 matters more than any
   further probe-corpus arm.

## Files

- `bias_bank.json` — every window logit at both spans, every candidate, plus
  each candidate's locator choice. The raw material for every number above.
- `bias_arms.json` — per-arm metrics, correlations, pair counts, bucket table.
- `bias_correct.py` — the three corrections + `corr_with_n`
- `run_bias_arms.py` — the single inference pass that fills the bank
- `score_bias_arms2.py` + `score_bias_corrections.txt` — the full arm grid as
  produced (the earlier `score_bias.txt` belongs to `REPORT_WIDTH.md`'s penalty
  sweep and is untouched)
- cross-references: `REPORT.md`, `REPORT_MAXSIM.md`, `REPORT_WIDTH.md`
