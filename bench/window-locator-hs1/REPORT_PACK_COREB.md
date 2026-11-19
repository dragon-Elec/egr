# Budget packing at 256 tokens on CoREB: FAILS C1, and the top-1 gain is not significant

**Verdict: neither arm clears C1. Packing closes for good. No Rust wiring.**

This *was* a valid test of packing — unlike the probe — and the honest result is
that it does not improve recall, while its top-1 gain is inside noise.

Pre-registered in `PREREG_PACK_COREB.md` (commit **`04f3324`**) before any number
in this file existed, including the statement that C1 requires roughly 116/120.

## The test was real this time

| | probe (600 budget) | **CoREB (256 budget)** |
|---|---:|---:|
| candidates that ever reached the budget | **6 of 1001** | **851 of 1800** |
| candidates that packed the whole chunk | **922 of 1021** | 835 of 1800 |
| actually compressed | 79 | **962** |
| spans (median) | 1 | 1 (max 6) |

**47 % of CoREB candidates bound at 256 tokens** and 53 % were genuinely
compressed into fewer tokens. The budget is doing work here; the probe's null was
structural, this one is a measurement.

## Results (n = 120, same sample and tree as the banked baseline)

| arm | found@10 | Wilson 95 % | top1 | Wilson 95 % | pairs/q |
|---|---:|---|---:|---|---:|
| **`off` (banked)** | **103/120** | [0.785, 0.910] | 64/120 | [0.444, 0.620] | 15.0 |
| P1-256 pack-free | 102/120 | [0.775, 0.903] | **69/120** | [0.486, 0.660] | 15.0 |
| P2-256 head-anchored | 102/120 | [0.775, 0.903] | 67/120 | [0.469, 0.644] | 15.0 |

**Candidate-set parity, verified**: my `--fast` union is **15 candidates on every
one of the 120 queries, total 1800 — identical per query to the banked `off`
arm's pair count**. So the arms rank exactly the candidates the baseline ranked;
only the judged text differs. This is not a comparison across different pools.

### Criteria

| # | criterion | P1-256 | P2-256 |
|---|---|---|---|
| **C1** | found@10 **exceeds** 103 with **non-overlapping** Wilson bands | **FAIL** — 102 < 103, bands overlap heavily | **FAIL** — same |
| **C2** | top1 does not fall below 64 outside the band | PASS — 69 ≥ 64 | PASS — 67 ≥ 64 |

**C1 fails for both arms, so packing closes.** The brief's rule is explicit and
was pre-registered: a pass requires C1 AND C2.

## The top-1 gain is real but NOT significant — do not oversell it

Both arms *gain* top-1 (69 and 67 against 64). That is the most interesting
number in the lane, so it gets the statistical treatment rather than a victory
lap. Paired McNemar on the 120 queries:

| arm | top-1 gains | top-1 losses | exact McNemar p |
|---|---:|---:|---:|
| P1-256 | 13 | 8 | **0.383** |
| P2-256 | 11 | 8 | **0.648** |

Both are far from significant: **+5 net top-1 hits out of 120 is noise**, and it
is bought with 21–23 queries changing top-1 in each direction — churn, not
improvement. If the gate had been "top1 ≥ 64" alone, this would have "passed"
for a churn that a sign test cannot distinguish from chance.

## Head anchoring: no measurable benefit, and a small cost

P2 includes the head window by construction, which the design required. Measured:

- top1 **67 vs P1's 69** — anchoring *costs* two top-1 hits.
- found@10 identical at 102.
- They disagree on top-1 in only 4 of 120 queries (idx 14, 45, 67, 69).

So the requirement is satisfiable at no recall cost, and it does not buy anything
either. Reported because the brief called it an explicit design requirement, not
because the data supports preferring it.

## Why packing fails here — and it is not an implementation fault

The mechanism is verified end to end (source-order reconstruction, merged spans,
verbatim text — see the printed example in `pack_coreb.err`). The problem is what
a 256-token selection of a *code* document is:

- CoREB documents are solution programs. A MaxSim-selected 256-token set keeps
  the passages whose vocabulary matches the problem statement — usually the
  function signature and the inner loop — and **drops the imports, the type
  declarations and the `main` harness**, which is exactly the context that makes
  a solution file identifiable.
- `off`'s head slice keeps the first 110 words, which for these files is the
  includes/package/imports plus the first signature — a compact but structurally
  informative prefix.
- This is consistent with the whole saga's most-repeated finding: **the head
  slice is a strong baseline on code**, and every attempt to beat it with a
  selected subset has failed (`pick` 102/53, `maxsim-rrf` 102/61, `pack` 102/69).

The top-1 churn is real: selection sometimes finds the answer passage and
sometimes scatters past it. The net is zero.

## What this closes

| packing attempt | valid test? | found@10 vs off | top1 vs off |
|---|---|---|---|
| BM25-pack (`REPORT_BM25.md`) | **no** — selector matched nothing | — | — |
| probe 600-token (`REPORT_PACK.md`) | **no** — budget never bound | 45 = 45 | +1 |
| **CoREB 256-token (this)** | **yes** — 851/1800 bound | **102 vs 103** | +5 (p=0.38) |

Three attempts, one valid test, and it says packing does not improve recall on
egr's input shape. **Packing closes.** The remaining honest statement is that
head-slice judging is hard to beat, which is now supported by four independent
arms across two corpora.

## Residuals

- **n = 120, one release, one sample.** Wilson bands reported; the recall
  difference (1 query) is far inside them.
- **Doc-group grading** is coarse (any chunk of the right file counts), which
  *favours* recall for both arms equally and cannot explain a null.
- The 256-token budget was fixed by the brief and pre-registered; **no budget
  sweep was run** and none is proposed — a lower budget would test compression
  more aggressively but the head-slice advantage has survived every compression
  tried so far.
- `max_pair_tokens` **1397**, under the 2048 ceiling. No truncation trap.
- Wall time **400 s** for 120 queries × 2 arms in one hs1 session.

## Files

- `PREREG_PACK_COREB.md` — criteria, committed at `04f3324` before any number
- `run_pack_coreb.py` — the harness (reuses `coreb_gate.py`'s sampling verbatim)
- `pack_coreb_arms.json` — every arm, every per-query rank/top1/candidate count,
  and the packing breakdown
- `pack_coreb.err` — per-query progress and the printed pack example
