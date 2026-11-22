# REPORT — query-agnostic content-aware slice: NULL

Pre-registration: `d3a8911` (committed before any inference).
Run: `run_slice_arms.py` -> `slice_arms.json`, 50 queries, 3,213 pairs, 107 s.
Artifact: `hs-rerank-1:fa59a8798e868226:609d8f4c067cd395` (same as `arms.json`).

## Result

| arm | found@10 | top1 | MRR | Δfound | Δtop1 |
|---|---|---|---|---|---|
| **A** (first 110 words, SHIPPED) | **45** | **36** | **0.7808** | — | — |
| S1 head60 + densest 50 | 43 | 35 | 0.7539 | **−2** | **−1** |
| S2 head60 + tail50 | 42 | 34 | 0.7441 | **−3** | **−2** |
| S3 head40 + stride70 | 44 | 34 | 0.7557 | **−1** | **−2** |

**C1 (found ≥ 46): FAIL on all three. C2 (top1 ≥ 36): FAIL on all three.**
The head slice stays. This cell is closed.

## The pre-registered ceiling was the real answer

Stated in the pre-reg before the run: only **92 of 1,071 candidates (8.6%)**
exceed 110 words, so 979 candidates receive byte-identical text under every
arm. A large gain was arithmetically impossible; a null was expected.

Stronger than that, and only visible after the run: **only 7 of 50 queries
have a relevant candidate long enough to slice at all.** The mechanism has
seven chances to act and 43 queries where it is inert by construction.

## Where it acted, it half-worked — and that is the interesting part

8 rank improvements across 3 arms, and the pre-registered target case moved:

| idx | query | A | S1 |
|---|---|---|---|
| **40** | which peripheral kept dropping and coming back | 15 | **12** |
| 10 | what keeps ailing pods from being sent traffic | 7 | **3** |
| 1 | keeping a session alive without asking to sign in | 2 | **1** |
| 17 | preventing a burst of keystrokes spamming the endpoint | 14 | 12 |
| 9 | after uploading, how do we know the change took effect | 20 | 19 |
| 42 | disk turned unwritable following metadata damage | 6 | 4 (S2/S3) |

`idx40` is exactly the case this was built for — the `USB disconnect` line at
word 162 — and S1 moved it 15 → 12 by reaching that line. **The mechanism
works as designed.** The hypothesis about *why* the head slice fails was
correct.

## Why it still lost

The losses are not noise; they are the same disease in reverse:

| idx | query | A | S1 | what the arm did |
|---|---|---|---|---|
| **45** | excessive heat triggered an emergency halt | 1 | **10** | cut a `dmesg` line mid-record |
| **49** | Call Trace | 1 | **13** | cut a stack trace mid-frame |
| 41 | machine punished a heavy compilation by terminating | 8 | 11 | same |

And the perfect stratum broke: **lexical 24/24 → 23/23.** Those are the queries
where the answer is an exact identifier, and every one of them was rank 1 under
the head slice. The head slice is not merely "an opener" — in a log or a stack
trace, the *repeated record structure* at the top of the chunk is what tells a
cross-encoder it is looking at a log at all. Replacing filler with "denser"
lines removes the format signature.

So the two effects are opposed and roughly equal in magnitude: +8 improvements
where the answer is late, −5 regressions (several catastrophic, 1→10, 1→13)
where the head slice's dumb-but-consistent shape was doing the identifying.
Net −2.

**This is the fourth selector family to land on or below the constant**, and it
is the same lesson as pick32 / pack-256 / BM25-select / whole-file: the head
slice wins because it preserves what the unit IS, and every attempt to spend
the budget on "better" content spends the identity budget instead.

## Cost

Pair count identical by construction (1,071 per arm, vs A's 1,071/query
average). Wall: A 34.4 s, S1 38.6 s, S2 33.8 s, S3 33.6 s — within noise, so
C3 passes on every arm. The arms are free; they are simply worse.

## What is now closed

Query-agnostic content-aware slicing is measured-dead on the probe. Do not
re-open without a new pre-registration. Combined with the earlier work, the
complete list of measured-dead ways to choose what the judge reads:

| family | probe | CoREB |
|---|---|---|
| head slice (SHIPPED) | **45 / 36** | **103 / 64** |
| pick32 (MaxSim window) | 47 / 35 | 102 / 53 |
| pack-256 | 45 / 37 | 102 / 69 |
| BM25 selector | 44 / 35 | — |
| whole file ≤2048 | 43 / 37 | 103 / 70 |
| **content-aware slice** | **43 / 35** | not run |

## Honest residual

Per the pre-registered falsifier, this null is **not** a refutation of the
mechanism — it is a statement that the probe cannot answer the question, since
only 7 of 50 queries can engage. The pre-reg named CoREB (24.7% multi-chunk) as
the honest next step. That is a real open question, not a closed one.

But the cost/benefit is now visible: the mechanism's best case is +3 ranks on
one query, and its worst case is −12 on another, in the same run. The
expected value over a corpus with more long chunks is not obviously positive,
and the effect it fights (format signature) is stronger than the effect it
buys (late-answer reachability). I would not spend another run on it without
a reason to believe CoREB's long chunks differ in kind from the probe's.
