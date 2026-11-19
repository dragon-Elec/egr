# Slice WIDTH in the shipped path: does "just make it wider" work?

**ANSWER TO THE USER'S QUESTION: NO. A wider slice does not help at all.**
S150 → S400 all score **45/48 found@10, exactly A's**, and top3 *falls* from 40
to 39 from S200 up. There is no width that beats the shipped 110 words, so
**there is no one-constant change to make**. The fix is not a bigger slice.

The conditional window arms DO improve recall (47/48) but **cannot be shipped**
on the pre-registered latency guard — and the measurement reveals *why* their
gain exists, which is the more important result: **window-max awards a
length-dependent bonus, not a relevance gain.**

Measured on the same 50 queries / committed pools / hs1 judge as every other
report in this directory. S110 is arm A, loaded from `arms.json` and **never
re-run**.

## Provenance

| | |
|---|---|
| new code | `slice_width.py`, `run_width_arms.py`, `score_width_arms.py` |
| reused unchanged | `judge_hs1.py`, `locator_maxsim.py`, `potion_static.py`, `metrics.py`, `pools.json` |
| reference arm | `arms.json` `rank_A` = S110 (loaded, not re-run) |
| hs1 artifact | `hs-rerank-1:fa59a8798e868226:609d8f4c067cd395` |
| git | harness at `2783e2c` + this lane's files. **No `src/` change.** |
| runtime | Python ORT 1.27 + numpy potion. **REPLICA NUMBERS** — rank order transfers, ms do not. |
| tokenizer trap | `max_chunk_tokens 978`, `n_tokens == 512` count **0**. No baked cap. |
| hs1 truncation | max pair **1047** tokens of an 8192 ceiling. Nothing cut. |

## Pre-registered criteria (written before the sweep)

1. **C1** — does any plain wider slice (S150..S400) beat A on found@10 (45)
   *without* losing top1 (36)?
2. **C2** — if not, a conditional-window arm must reach found@10 ≥ 46 **and**
   top3 ≥ 41.
3. **C3** — median per-query judgment cost must stay ≤ **1.5×** A's.

## Part 1 — plain slice width (the direct answer)

One text per chunk, top-N words, no picker — exactly `slice_words` today.
**Identical pair count to the shipped arm (25/query).**

| arm | top1 | top3 | found@10 | MRR |
|---|---|---|---|---|
| **S110 (A, shipped)** | **36/48** | **40/48** | **45/48** | **.8133** |
| S150 | 36/48 | 40/48 | 45/48 | .8128 |
| S200 | 36/48 | **39/48** | 45/48 | .8113 |
| S250 | 36/48 | 39/48 | 45/48 | .8111 |
| S300 | 36/48 | 39/48 | 45/48 | .8111 |
| S400 | 36/48 | 39/48 | 45/48 | .8111 |

**C1: FAIL on every width.** No wider slice beats A on found@10; S200 and up
*lose* a top3 and a little MRR.

**Why, structurally:** only **3 of 50 chunks exceed 110 words** (167, 247, 262),
so S250 can change at most one chunk and **S300/S400 change nothing at all** —
their rows are identical to S250 down to the MRR digit. A wider slice is not a
wider *view* of most of this corpus; it is a no-op that costs a little
dilution on the three long chunks.

## Part 2 — conditional windowing (the deployable rule, never run before)

Rule: chunks ≤ **40 words** are never windowed (the shredding guard); a chunk
whose token count fits the span is sent whole; longer chunks are cut into
`span`-token windows at `span/2` stride, hs1 scores them all, keep the max.

| arm | top1 | top3 | found@10 | MRR | pairs/q | × A |
|---|---|---|---|---|---|---|
| S110 (A) | 36/48 | 40/48 | 45/48 | .8133 | 25 | 1.00 |
| **B32** (32-token windows) | 35/48 | **43/48** | **47/48** | **.8207** | 180 | **7.20** |
| **B64** (64-token windows) | 35/48 | 41/48 | **47/48** | .8072 | 96 | **3.82** |
| X200-32 (ceiling) | 35/48 | 43/48 | 46/48 | .8240 | 192 | 7.68 |

**C2 PASSES** for B32 (47 ≥ 46, 43 ≥ 41) and B64 (47, 41).
**C3 FAILS for all of them** — 7.2× and 3.8× the shipped pair count, against a
1.5× budget. In tokens (the cost that actually drives hs1): A is a median
**3144 doc-tokens/query**, B32 is **9257 (2.94×)**, B64 is **8326 (2.65×)**.
So even measured generously it is ~2.7× the inference, not 1.5×.

### The ceiling does not help

`X200-32` (max over the 200-word slice AND the best window) is **worse** than
plain B32 on found@10 (46 vs 47) and more expensive. The wide slice adds no
information the windows don't already have — it only adds another chance to
score well, which (see below) is not the same thing as scoring right.

## The finding that matters: window-max is a length bonus

`keep the max over N windows` gives a chunk with 46 windows 46 chances to score
high, and a 5-word chunk exactly one. Measured across all **1071 candidates**:

| windows on the candidate | n | median Δlogit vs its S110 slice | mean |
|---|---:|---:|---:|
| 1 (floor-protected or fits) | 610 | **+0.000** | +0.000 |
| 2–8 | 197 | +1.130 | +1.069 |
| 9–20 | 87 | +2.357 | +2.262 |
| 21–40 | 97 | +2.687 | +3.083 |
| 41+ | 80 | +2.487 | +2.731 |

`pearson(n_windows, Δlogit) = +0.639`. **The bonus is bought with window count,
not with relevance.** That is the multiple-comparisons artefact in its purest
form, and it explains B32's entire recall gain:

- B32 recovers exactly **two** queries that A misses: **idx 17 and idx 40**,
  both on the two longest chunks (61 and 55 windows on the winning candidate).
- To get those two it **loses top1 on idx 13 and idx 14 and gains one on idx 16**.
  idx 13 is the clean counterexample: its relevant chunk is **5 words**,
  floor-protected, so its logit is **identical** (−4.3520 in both arms) — it
  still drops 1 → 2 because `dmesg.log` got 46 windows, found one scoring
  −3.956, and overtook it. Nothing about relevance changed; a long chunk simply
  had more draws.

**A crude length penalty confirms the direction.** Re-scoring the stored
per-window hs1 scores with `score − pen·log1p(n_windows)`:

| penalty | top1 | top3 | found@10 | MRR |
|---|---:|---:|---:|---:|
| 0.00 (plain max) | 35 | 43 | **47** | .8207 |
| 0.25 | 35 | 41 | **47** | .7957 |
| 0.50 | 35 | 38 | 47 | .7899 |
| 1.00 | 33 | 35 | 43 | .7406 |

Recall survives a mild penalty but the ordering collapses fast — consistent
with "the gain is mostly extra draws" rather than "the gain is better
localisation". With n=48 and two recovered queries, **the honest conclusion is
that B32's 47/48 is not established evidence of better relevance.**

## The three diagnostic queries

| idx | phenomenon | rel words / tokens | A | B32 | B64 | X200-32 |
|---|---|---|---:|---:|---:|---:|
| **13** | shredding guard fired; **bias** cost it | 5 / 111 | **1** | 2 | 3 | 2 |
| **14** | its logit **rose** +0.52, still fell 1→4 | 71,21 / 367,64 | **1** | 4 | 4 | 4 |
| **40** | dilution, then found by windows | 262,167 / 746,514 | 15 | **2** | **1** | **2** |

- **idx 13** kept its exact logit and lost a rank — the clearest evidence the
  window-max bonus, not the answer, did the moving.
- **idx 14** is the same story with a positive logit delta: its own score went
  UP by 0.52 and it still fell from 1 to 4, because `syslog.log` and two
  `dmesg.log` chunks each had enough windows to find a −4.9 to −5.6.
- **idx 40** is genuine: the answer at word 162 of a 167-word chunk is
  unreachable at 110 words, and windows reach it. This is the one query in the
  set where the mechanism is real.

## Verdicts

| criterion | result |
|---|---|
| **C1** any plain width beats A on found@10 without losing top1 | **FAIL — none do (45 = 45 at every width, top3 40→39)** |
| **C2** conditional beats A on found@10 ≥ 46 and top3 ≥ 41 | **PASS for B32 (47, 43) and B64 (47, 41)** |
| **C3** median cost ≤ 1.5× A | **FAIL — 7.20× (B32), 3.82× (B64); 2.9×/2.7× in tokens** |

**Ship nothing.** C1 fails so there is no constant to change. C2 passes but C3
fails, and the bias analysis says the C2 pass is not trustworthy anyway.

## Residuals, stated plainly

- **The bias analysis is post-hoc.** The pre-registered arms were scored first;
  the Δlogit-vs-window-count table and the penalty sweep were computed after,
  because B32's gain was too clean to accept without asking where it came from.
  Its role is to cast doubt on B32, not to prove any alternative.
- **The penalty is crude** (`log1p(n_windows)`), not a calibrated correction. It
  establishes the *direction* and the *sensitivity*, not a defensible score.
- **A proper fix exists and was NOT built**: normalise window scores against the
  window-count distribution (e.g. a per-chunk expected max, or score windows and
  take a high quantile instead of the max). Any such rule needs its own
  pre-registered run.
- **n=48**, and B32's entire found@10 gain is 2 queries. Wilson intervals on
  47/48 vs 45/48 overlap almost completely.
- **Replica numbers**: Python ORT 1.27, numpy potion.
- Same corpus limitation as every report here: 3 long chunks out of 50, so
  "width" and "windowing" are questions about 6% of the corpus.

## Files

- `width_arms.json` — every arm: ranks, per-arm relevance logits, pair counts,
  and the full per-chunk window plan (`word_offset`/`n_windows` per relevant chunk)
- `width_arms.err` — per-query progress + the token assertions
- `score_width_arms.py` output (in `score_width.txt`)
- `slice_width.py`, `run_width_arms.py`, `score_width_arms.py` — harness
- `win_scores.json` — every per-window hs1 score for every candidate (1071
  candidates), the raw material for the bias analysis
- `bias_check.py`, `score_bias.txt` — the reproducible length-bias check and
  penalty sweep quoted above; posts-hoc and labelled as such
- cross-references: `REPORT.md` (A/B/C arms), `REPORT_MAXSIM.md` (the locator
  and the 32/48-token post-hoc arms)
