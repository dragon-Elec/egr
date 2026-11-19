# Pre-registration: the blend-max design (written BEFORE any number was computed)

This file is written first, on purpose. The design under test is the
orchestrator's own post-hoc derivation, so the criteria below were fixed before
this lane ran a single computation. Any number that appears in
`REPORT_BLEND.md` was produced after this file existed.

## The design under test

Score each candidate chunk as

    blend_score = max( head_slice_logit , located_window_logit )

where `head_slice_logit` is today's `slice_words(body, 110)` score (the shipped
unit) and `located_window_logit` is a 32-token window chosen by the static
per-token MaxSim locator, **only for candidates whose chunk is longer than the
slice and whose locator confidence clears a threshold**. Threshold `0` disables
the second draw entirely, which must reproduce today's behaviour exactly.

The claimed advantage over `pick32`: `pick32` REPLACES the head score, so it can
lose top-1 (it does: idx 6 and idx 14). A `max` cannot score a chunk worse than
today, so it can only add recall.

## Criteria

**C1 — quality.** found@10 ≥ 46, top3 ≥ 41, top1 ≥ 36 (no top1 loss vs A),
MRR ≥ .8133.

**C2 — cost.** pairs/query ≤ 1.5 × the shipped count (25/query).

**C3 — residual length dependence, bar relaxed DELIBERATELY.**
|corr(score, N)| < 0.20, not the 0.15 used for the max-over-all-windows arms.

*Why this relaxation is stated rather than silent:* a monotone blend is
structurally *allowed* to gain from a second draw — that is the whole point of
it — and only 379 of 1071 candidates ever get that second draw, so its
correlation is bounded well below a max over every window (`+0.298`). Demanding
0.15 here would fail the design for doing the thing it is designed to do. The
honest question is whether the residual is small enough that the *ranking* is
not dominated by window count, and 0.20 is the bar I am committing to before
seeing the number. If the measured value lands above it, the design is not
cleared, whatever its recall.

**C4 — monotonicity, the real safety property.** For every one of the 1071
candidates, `blend_score >= head_score`. A violation means the implementation
has a bug, not that the design is flawed. Count must be exactly 0 and is
reported exhaustively.

**C5 — threshold sensitivity.** Report conf thresholds 0.00 / 0.15 / 0.20 /
0.26 / 0.35 with all metrics, so the shipped constant comes from a curve rather
than from a lucky point.

## Reproduction obligation

The orchestrator's numbers are treated as a hypothesis to kill:

| arm | top1 | top3 | found@10 | MRR | pairs/q | corr |
|---|---|---|---|---|---|---|
| A shipped | 36/48 | 40/48 | 45/48 | .8133 | 25 | — |
| pick32 | 35/48 | 41/48 | 47/48 | .8094 | 25 | 0.000 |
| blendmax all windowed | 36/48 | 43/48 | 47/48 | .8302 | 29.0 | +0.184 |
| blendmax conf > 0.20 | 36/48 | 43/48 | 47/48 | **.8337** | **28.1** | +0.182 |
| blendmax conf > 0.26 | 36/48 | 44/48 | 46/48 | .8281 | 26.2 | +0.157 |

If these do not reproduce, the discrepancy is the headline and no Rust change
follows from it.

## A blocker found before running anything

`bias_bank.json` stores, per candidate: `logits` (all window logits),
`pick_window`, `pick_logit`, `pick_loc_score`, `windowed`, `reason`. It does
**not** store a head-slice (S110) logit — every other committed artifact stores
only ranks and the *best relevant* logit, not per-candidate scores.

So the blend cannot be computed from the bank as it stands. The missing quantity
is `slice_words(body, 110)` scored against the query, for all 1021 candidates in
the 48 scored queries. That is **one extra inference pass of 1021 pairs**, which
this lane runs rather than claiming the orchestrator's numbers cannot be checked.

## Rust reachability, checked before designing the implementation

`src/quick/potion.rs` exposes `PotionEmbedder::{open, embed_batch,
embed_query}` over an ORT graph whose output is the in-graph MEAN-POOLED
`embeddings` vector. It has **no per-token access** — the session declares one
pooled output and `ort` cannot expose undeclared tensors. The per-token MaxSim
locator therefore **cannot run in the shipped binary** without a new table
loader (the numpy path reads the dequantized embedding table out of the ONNX
protobuf).

Consequence, recorded now: if the blend clears C1–C5, the Rust implementation
can only use a **Rust-reachable picker**. The one available today is
potion-mean over candidate windows — which is the `B110` picker that destroyed
idx 42 in isolation. Under a monotone blend its failure mode is capped, so this
lane also measures **blend with the potion-mean picker** as the shippable
variant, and reports whether it holds the gain. If neither picker works in Rust,
the answer is "blocked on per-token table access" and no Rust change is made.
